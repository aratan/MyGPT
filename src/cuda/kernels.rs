//! Compilación NVRTC y lanzamiento de kernels CUDA en tiempo de ejecución.
//!
//! NVRTC compila CUDA C++ a PTX; el CUDA Driver API carga ese PTX y ejecuta
//! funciones sin requerir nvcc ni build.rs.
//! Los argumentos de kernel se pasan como punteros a sus valores ABI; el
//! llamador debe garantizar su validez y el layout esperado por el kernel.

use super::{
    dynamic, ContextInner, CudaBf16Buffer, CudaBuffer, CudaContext, CudaStream, Error, Result,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

const NVRTC_SUCCESS: c_int = 0;

type NvrtcProgram = *mut c_void;
type NvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type NvrtcCompileProgram = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
type NvrtcGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
type NvrtcGetText = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
type NvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

struct NvrtcApi {
    _library: dynamic::Library,
    create_program: NvrtcCreateProgram,
    compile_program: NvrtcCompileProgram,
    get_ptx_size: NvrtcGetSize,
    get_ptx: NvrtcGetText,
    get_log_size: NvrtcGetSize,
    get_log: NvrtcGetText,
    destroy_program: NvrtcDestroyProgram,
}

impl NvrtcApi {
    unsafe fn load() -> Result<Self> {
        let library = dynamic::Library::open_candidates(
            &["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"],
            "No se pudo cargar NVRTC. Instala el runtime NVIDIA NVRTC compatible",
        )?;
        Ok(Self {
            create_program: library.symbol("nvrtcCreateProgram")?,
            compile_program: library.symbol("nvrtcCompileProgram")?,
            get_ptx_size: library.symbol("nvrtcGetPTXSize")?,
            get_ptx: library.symbol("nvrtcGetPTX")?,
            get_log_size: library.symbol("nvrtcGetProgramLogSize")?,
            get_log: library.symbol("nvrtcGetProgramLog")?,
            destroy_program: library.symbol("nvrtcDestroyProgram")?,
            _library: library,
        })
    }

    fn compile(&self, source: &str, name: &str, architecture: &str) -> Result<Vec<u8>> {
        let source =
            CString::new(source).map_err(|_| Error::new("El código CUDA contiene un byte NUL"))?;
        let name =
            CString::new(name).map_err(|_| Error::new("Nombre de programa CUDA inválido"))?;
        let arch_option = CString::new(format!("--gpu-architecture={architecture}"))
            .map_err(|_| Error::new("Arquitectura CUDA inválida"))?;
        let options = [arch_option.as_ptr()];
        let mut program = std::ptr::null_mut();

        check_nvrtc(
            unsafe {
                (self.create_program)(
                    &mut program,
                    source.as_ptr(),
                    name.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            "nvrtcCreateProgram",
        )?;

        let result = unsafe { (self.compile_program)(program, 1, options.as_ptr()) };
        if result != NVRTC_SUCCESS {
            let log = self
                .program_log(program)
                .unwrap_or_else(|_| format!("NVRTC devolvió código {result} sin log"));
            unsafe {
                (self.destroy_program)(&mut program);
            }
            return Err(Error::new(format!("Error compilando kernel CUDA:\n{log}")));
        }

        let mut ptx_size = 0usize;
        let size_status = unsafe { (self.get_ptx_size)(program, &mut ptx_size) };
        if let Err(error) = check_nvrtc(size_status, "nvrtcGetPTXSize") {
            unsafe {
                (self.destroy_program)(&mut program);
            }
            return Err(error);
        }
        if ptx_size == 0 {
            unsafe {
                (self.destroy_program)(&mut program);
            }
            return Err(Error::new("NVRTC generó un PTX vacío"));
        }
        let mut ptx = vec![0u8; ptx_size];
        let status = unsafe { (self.get_ptx)(program, ptx.as_mut_ptr().cast::<c_char>()) };
        unsafe {
            (self.destroy_program)(&mut program);
        }
        check_nvrtc(status, "nvrtcGetPTX")?;
        Ok(ptx)
    }

    fn program_log(&self, program: NvrtcProgram) -> Result<String> {
        let mut size = 0usize;
        check_nvrtc(
            unsafe { (self.get_log_size)(program, &mut size) },
            "nvrtcGetProgramLogSize",
        )?;
        if size == 0 {
            return Ok(String::new());
        }
        let mut log = vec![0u8; size];
        check_nvrtc(
            unsafe { (self.get_log)(program, log.as_mut_ptr().cast::<c_char>()) },
            "nvrtcGetProgramLog",
        )?;
        let end = log.iter().position(|byte| *byte == 0).unwrap_or(log.len());
        Ok(String::from_utf8_lossy(&log[..end]).into_owned())
    }
}

/// Módulo PTX cargado en un contexto CUDA.
fn cached_function_handle(
    cache: &Mutex<HashMap<String, usize>>,
    name: &str,
    lookup: impl FnOnce() -> Result<NonNull<c_void>>,
) -> Result<NonNull<c_void>> {
    let mut functions = cache
        .lock()
        .map_err(|_| Error::new("Cache de funciones CUDA envenenada"))?;
    if let Some(&pointer) = functions.get(name) {
        return NonNull::new(pointer as *mut c_void)
            .ok_or_else(|| Error::new("Cache CUDA contiene una función nula"));
    }
    let function = lookup()?;
    functions.insert(name.to_owned(), function.as_ptr() as usize);
    Ok(function)
}

pub struct CudaKernelModule {
    context: Arc<ContextInner>,
    module: NonNull<c_void>,
    // CUfunction permanece válido mientras viva el módulo; evita repetir
    // cuModuleGetFunction en cada operación y cada capa del modelo.
    functions: Mutex<HashMap<String, usize>>,
    _nvrtc: NvrtcApi,
}

impl CudaKernelModule {
    /// Compila código CUDA C++ con NVRTC y carga el PTX en el dispositivo.
    /// Para una RTX 4060 (Ada Lovelace), usa compute_89.
    pub fn compile(
        context: &CudaContext,
        source: &str,
        program_name: &str,
        architecture: &str,
    ) -> Result<Self> {
        if !valid_architecture(architecture) {
            return Err(Error::new(
                "Arquitectura NVRTC inválida; usa por ejemplo compute_89",
            ));
        }
        context.inner.make_current()?;
        let nvrtc = unsafe { NvrtcApi::load()? };
        let ptx = nvrtc.compile(source, program_name, architecture)?;
        let mut raw_module = std::ptr::null_mut();
        check_cuda(
            unsafe {
                (context.inner.api.module_load_data)(&mut raw_module, ptx.as_ptr().cast::<c_void>())
            },
            "cuModuleLoadData",
        )?;
        let module =
            NonNull::new(raw_module).ok_or_else(|| Error::new("CUDA devolvió un módulo nulo"))?;
        Ok(Self {
            context: Arc::clone(&context.inner),
            module,
            functions: Mutex::new(HashMap::new()),
            _nvrtc: nvrtc,
        })
    }

    /// Compila el conjunto inicial de operaciones FP32 de uso general.
    pub fn compile_builtin_ops(context: &CudaContext, architecture: &str) -> Result<Self> {
        Self::compile(context, BUILTIN_KERNELS, "mygpt_ops.cu", architecture)
    }

    /// Busca filas de una tabla de embeddings usando IDs u32.
    pub fn embedding_lookup(
        &self,
        context: &CudaContext,
        ids: &[u32],
        table: &CudaBuffer,
        vocab_size: usize,
        embedding_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<CudaBuffer> {
        if !Arc::ptr_eq(&self.context, &context.inner) {
            return Err(Error::new("El contexto no coincide con el módulo CUDA"));
        }
        if ids.is_empty()
            || vocab_size == 0
            || embedding_dim == 0
            || table.len
                < vocab_size
                    .checked_mul(embedding_dim)
                    .ok_or_else(|| Error::new("Tabla de embeddings fuera de rango"))?
        {
            return Err(Error::new("Dimensiones inválidas para embedding lookup"));
        }
        if ids.iter().any(|id| *id as usize >= vocab_size) {
            return Err(Error::new("Token ID fuera del vocabulario"));
        }
        if !Arc::ptr_eq(&self.context, &table.context) {
            return Err(Error::new(
                "La tabla de embeddings pertenece a otro contexto CUDA",
            ));
        }
        if let Some(stream) = stream {
            if !Arc::ptr_eq(&self.context, &stream.context) {
                return Err(Error::new("El stream pertenece a otro contexto CUDA"));
            }
        }
        let mut id_buffer = context.allocate_f32(ids.len())?;
        let encoded: Vec<f32> = ids.iter().map(|id| f32::from_bits(*id)).collect();
        id_buffer.copy_from_host(&encoded)?;
        let output_len = ids
            .len()
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Output embeddings fuera de rango"))?;
        let output = context.allocate_f32(output_len)?;
        let mut ids_ptr = id_buffer.pointer;
        let mut table_ptr = table.pointer;
        let mut output_ptr = output.pointer;
        let mut token_count = ids.len() as u64;
        let mut vocab = vocab_size as u64;
        let mut dim = embedding_dim as u64;
        let mut args = [
            (&mut ids_ptr as *mut u64).cast::<c_void>(),
            (&mut table_ptr as *mut u64).cast::<c_void>(),
            (&mut output_ptr as *mut u64).cast::<c_void>(),
            (&mut token_count as *mut u64).cast::<c_void>(),
            (&mut vocab as *mut u64).cast::<c_void>(),
            (&mut dim as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("embedding_lookup_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(output_len)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )?;
        }
        // IDs deben permanecer vivos hasta que el kernel haya consumido el buffer.
        // La sincronización local evita liberar el buffer prematuramente.
        if let Some(stream) = stream {
            stream.synchronize()?;
        } else {
            context.synchronize()?;
        }
        Ok(output)
    }

    /// Suma un vector bias a cada fila de una matriz row-major [rows, columns].
    pub fn add_bias_last_dim(
        &self,
        input: &CudaBuffer,
        bias: &CudaBuffer,
        output: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones bias CUDA fuera de rango"))?;
        if rows == 0
            || columns == 0
            || input.len < total
            || output.len < total
            || bias.len < columns
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en bias CUDA",
            ));
        }
        self.validate_contexts(&[input, bias, output], stream)?;
        let mut input_arg = input.pointer;
        let mut bias_arg = bias.pointer;
        let mut output_arg = output.pointer;
        let mut rows_arg =
            u64::try_from(rows).map_err(|_| Error::new("Filas bias fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas bias fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut bias_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("add_bias_last_dim_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Añade embeddings posicionales [seq_len, dim] a activaciones [batch, seq_len, dim].
    pub fn add_position_embeddings(
        &self,
        hidden: &CudaBuffer,
        positions: &CudaBuffer,
        output: &mut CudaBuffer,
        batch_size: usize,
        seq_len: usize,
        embedding_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let token_count = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("Dimensiones batch/seq fuera de rango"))?;
        let total = token_count
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Dimensiones de embeddings posicionales fuera de rango"))?;
        let position_len = seq_len
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Tabla posicional fuera de rango"))?;
        if batch_size == 0
            || seq_len == 0
            || embedding_dim == 0
            || hidden.len < total
            || output.len < total
            || positions.len < position_len
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en embeddings posicionales CUDA",
            ));
        }
        self.validate_contexts(&[hidden, positions, output], stream)?;
        let mut hidden_arg = hidden.pointer;
        let mut positions_arg = positions.pointer;
        let mut output_arg = output.pointer;
        let mut token_count_arg = u64::try_from(token_count)
            .map_err(|_| Error::new("Número de tokens fuera de rango"))?;
        let mut seq_len_arg = u64::try_from(seq_len)
            .map_err(|_| Error::new("Longitud de secuencia fuera de rango"))?;
        let mut dim_arg = u64::try_from(embedding_dim)
            .map_err(|_| Error::new("Dimensión embedding fuera de rango"))?;
        let mut args = [
            (&mut hidden_arg as *mut u64).cast::<c_void>(),
            (&mut positions_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut token_count_arg as *mut u64).cast::<c_void>(),
            (&mut seq_len_arg as *mut u64).cast::<c_void>(),
            (&mut dim_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("add_position_embeddings_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Añade posiciones empezando en `position_offset` (decodificación incremental).
    pub fn add_position_embeddings_at(
        &self,
        hidden: &CudaBuffer,
        positions: &CudaBuffer,
        output: &mut CudaBuffer,
        batch_size: usize,
        seq_len: usize,
        embedding_dim: usize,
        position_offset: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let token_count = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("Dimensiones batch/seq fuera de rango"))?;
        let total = token_count
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Dimensiones de embeddings posicionales fuera de rango"))?;
        let required_positions = position_offset
            .checked_add(seq_len)
            .ok_or_else(|| Error::new("Offset posicional fuera de rango"))?;
        if batch_size == 0
            || seq_len == 0
            || embedding_dim == 0
            || hidden.len < total
            || output.len < total
            || positions.len < required_positions.saturating_mul(embedding_dim)
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en embeddings posicionales CUDA",
            ));
        }
        self.validate_contexts(&[hidden, positions, output], stream)?;
        let mut hidden_arg = hidden.pointer;
        let mut positions_arg = positions.pointer;
        let mut output_arg = output.pointer;
        let mut token_count_arg = u64::try_from(token_count)
            .map_err(|_| Error::new("Número de tokens fuera de rango"))?;
        let mut seq_len_arg = u64::try_from(seq_len)
            .map_err(|_| Error::new("Longitud de secuencia fuera de rango"))?;
        let mut dim_arg = u64::try_from(embedding_dim)
            .map_err(|_| Error::new("Dimensión embedding fuera de rango"))?;
        let mut offset_arg = u64::try_from(position_offset)
            .map_err(|_| Error::new("Offset posicional fuera de rango"))?;
        let mut args = [
            (&mut hidden_arg as *mut u64).cast::<c_void>(),
            (&mut positions_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut token_count_arg as *mut u64).cast::<c_void>(),
            (&mut seq_len_arg as *mut u64).cast::<c_void>(),
            (&mut dim_arg as *mut u64).cast::<c_void>(),
            (&mut offset_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("add_position_embeddings_offset_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Copia K/V nuevos `[batch, heads, tokens, head_dim]` a la cache en `offset`.
    pub fn append_kv(
        &self,
        source: &CudaBuffer,
        destination: &mut CudaBuffer,
        batch: usize,
        heads: usize,
        tokens: usize,
        capacity: usize,
        head_dim: usize,
        offset: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(tokens))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Dimensiones K/V fuera de rango"))?;
        if batch == 0
            || heads == 0
            || tokens == 0
            || head_dim == 0
            || capacity == 0
            || offset
                .checked_add(tokens)
                .map_or(true, |end| end > capacity)
            || source.len < total
            || destination.len
                < batch
                    .saturating_mul(heads)
                    .saturating_mul(capacity)
                    .saturating_mul(head_dim)
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles al añadir K/V a la cache",
            ));
        }
        self.validate_contexts(&[source, destination], stream)?;
        let mut source_arg = source.pointer;
        let mut destination_arg = destination.pointer;
        let mut batch_arg = u64::try_from(batch).map_err(|_| Error::new("batch fuera de rango"))?;
        let mut heads_arg = u64::try_from(heads).map_err(|_| Error::new("heads fuera de rango"))?;
        let mut tokens_arg =
            u64::try_from(tokens).map_err(|_| Error::new("tokens fuera de rango"))?;
        let mut capacity_arg =
            u64::try_from(capacity).map_err(|_| Error::new("capacity fuera de rango"))?;
        let mut head_dim_arg =
            u64::try_from(head_dim).map_err(|_| Error::new("head_dim fuera de rango"))?;
        let mut offset_arg =
            u64::try_from(offset).map_err(|_| Error::new("offset fuera de rango"))?;
        let mut args = [
            (&mut source_arg as *mut u64).cast::<c_void>(),
            (&mut destination_arg as *mut u64).cast::<c_void>(),
            (&mut batch_arg as *mut u64).cast::<c_void>(),
            (&mut heads_arg as *mut u64).cast::<c_void>(),
            (&mut tokens_arg as *mut u64).cast::<c_void>(),
            (&mut capacity_arg as *mut u64).cast::<c_void>(),
            (&mut head_dim_arg as *mut u64).cast::<c_void>(),
            (&mut offset_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("append_kv_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Atención causal sobre una cache K/V previamente rellenada.
    pub fn cached_attention(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        output: &mut CudaBuffer,
        batch: usize,
        heads: usize,
        query_len: usize,
        capacity: usize,
        offset: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let rows = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(query_len))
            .ok_or_else(|| Error::new("Filas de atención cacheadas fuera de rango"))?;
        let total = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new("Dimensiones de atención cacheadas fuera de rango"))?;
        let cache_len = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(capacity))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Cache K/V fuera de rango"))?;
        if batch == 0
            || heads == 0
            || query_len == 0
            || head_dim == 0
            || offset
                .checked_add(query_len)
                .map_or(true, |end| end > capacity)
            || queries.len < total
            || keys.len < cache_len
            || values.len < cache_len
            || output.len < total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en atención cacheada CUDA",
            ));
        }
        self.validate_contexts(&[queries, keys, values, output], stream)?;
        let mut q = queries.pointer;
        let mut k = keys.pointer;
        let mut v = values.pointer;
        let mut o = output.pointer;
        let mut batch_arg = u64::try_from(batch).map_err(|_| Error::new("batch fuera de rango"))?;
        let mut heads_arg = u64::try_from(heads).map_err(|_| Error::new("heads fuera de rango"))?;
        let mut query_arg =
            u64::try_from(query_len).map_err(|_| Error::new("query_len fuera de rango"))?;
        let mut capacity_arg =
            u64::try_from(capacity).map_err(|_| Error::new("capacity fuera de rango"))?;
        let mut offset_arg =
            u64::try_from(offset).map_err(|_| Error::new("offset fuera de rango"))?;
        let mut head_dim_arg =
            u64::try_from(head_dim).map_err(|_| Error::new("head_dim fuera de rango"))?;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut o as *mut u64).cast::<c_void>(),
            (&mut batch_arg as *mut u64).cast::<c_void>(),
            (&mut heads_arg as *mut u64).cast::<c_void>(),
            (&mut query_arg as *mut u64).cast::<c_void>(),
            (&mut capacity_arg as *mut u64).cast::<c_void>(),
            (&mut offset_arg as *mut u64).cast::<c_void>(),
            (&mut head_dim_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("cached_attention_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Atención GQA cacheada: consultas nuevas y cache K/V con menos cabezales KV.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_cached_attention(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        output: &mut CudaBuffer,
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        query_len: usize,
        capacity: usize,
        offset: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if q_heads == 0 || kv_heads == 0 || q_heads % kv_heads != 0 {
            return Err(Error::new("Cabezales GQA inválidos"));
        }
        let rows = batch
            .checked_mul(q_heads)
            .and_then(|n| n.checked_mul(query_len))
            .ok_or_else(|| Error::new("Filas de atención GQA cacheadas fuera de rango"))?;
        let total = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new("Dimensiones de atención GQA cacheadas fuera de rango"))?;
        let cache_len = batch
            .checked_mul(kv_heads)
            .and_then(|n| n.checked_mul(capacity))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Cache K/V GQA fuera de rango"))?;
        if batch == 0
            || query_len == 0
            || head_dim == 0
            || offset
                .checked_add(query_len)
                .map_or(true, |end| end > capacity)
            || queries.len < total
            || keys.len < cache_len
            || values.len < cache_len
            || output.len < total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en atención GQA cacheada CUDA",
            ));
        }
        self.validate_contexts(&[queries, keys, values, output], stream)?;
        let mut q = queries.pointer;
        let mut k = keys.pointer;
        let mut v = values.pointer;
        let mut o = output.pointer;
        let mut b = batch as u64;
        let mut qh = q_heads as u64;
        let mut kvh = kv_heads as u64;
        let mut ql = query_len as u64;
        let mut cap = capacity as u64;
        let mut off = offset as u64;
        let mut d = head_dim as u64;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut o as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut qh as *mut u64).cast::<c_void>(),
            (&mut kvh as *mut u64).cast::<c_void>(),
            (&mut ql as *mut u64).cast::<c_void>(),
            (&mut cap as *mut u64).cast::<c_void>(),
            (&mut off as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("gqa_cached_attention_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// GELU aproximada usada habitualmente en GPT, aplicada elemento a elemento.
    pub fn gelu(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[input, output], stream, len, false)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud GELU fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("gelu_erf_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// SiLU (Swish-Gated Linear Unit): output[i] = input[i] * sigmoid(input[i]).
    pub fn silu(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[input, output], stream, len, false)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg = u64::try_from(len).map_err(|_| Error::new("Longitud SiLU fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("silu_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// SiLU backward: gradient de silu(x) respecto a x.
    pub fn silu_backward(
        &self,
        input: &CudaBuffer,
        gradient: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[input, gradient, output], stream, len, false)?;
        let mut input_arg = input.pointer;
        let mut grad_arg = gradient.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg = u64::try_from(len).map_err(|_| Error::new("Longitud SiLU backward fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut grad_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("silu_backward_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Suma dos vectores residentes en VRAM: output[i] = a[i] + b[i].
    pub fn elementwise_add(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[a, b, output], stream, len, false)?;
        let len_arg = u64::try_from(len).map_err(|_| Error::new("Longitud CUDA fuera de rango"))?;
        let mut a_arg = a.pointer;
        let mut b_arg = b.pointer;
        let mut out_arg = output.pointer;
        let mut n_arg = len_arg;
        let mut args = [
            (&mut a_arg as *mut u64).cast::<c_void>(),
            (&mut b_arg as *mut u64).cast::<c_void>(),
            (&mut out_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("elementwise_add_f32")?;
        let blocks = blocks_for(len)?;
        unsafe { kernel.launch([blocks, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Multiplica dos vectores residentes en VRAM: output[i] = a[i] * b[i].
    pub fn elementwise_mul(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[a, b, output], stream, len, false)?;
        let mut a_arg = a.pointer;
        let mut b_arg = b.pointer;
        let mut out_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud CUDA fuera de rango"))?;
        let mut args = [
            (&mut a_arg as *mut u64).cast::<c_void>(),
            (&mut b_arg as *mut u64).cast::<c_void>(),
            (&mut out_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("elementwise_mul_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Escala un vector residente en VRAM: output[i] = input[i] * factor.
    pub fn scale(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        factor: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[input, output], stream, len, false)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud CUDA fuera de rango"))?;
        let mut factor_arg = factor;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
            (&mut factor_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("scale_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Softmax estable por fila para una matriz row-major [rows, columns].
    /// Atención causal sobre Q/K/V [batch, heads, seq, head_dim].
    /// Reordena [batch, seq, heads, head_dim] <-> [batch, heads, seq, head_dim].
    pub fn reorder_heads(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        merge: bool,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = batch
            .checked_mul(seq)
            .and_then(|n| n.checked_mul(heads))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Dimensiones de heads fuera de rango"))?;
        if batch == 0
            || seq == 0
            || heads == 0
            || head_dim == 0
            || input.len < total
            || output.len < total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en reorder_heads CUDA",
            ));
        }
        self.validate_contexts(&[input, output], stream)?;
        let mut src = input.pointer;
        let mut dst = output.pointer;
        let mut b = batch as u64;
        let mut s = seq as u64;
        let mut h = heads as u64;
        let mut d = head_dim as u64;
        let mut m = if merge { 1u32 } else { 0u32 };
        let mut args = [
            (&mut src as *mut u64).cast::<c_void>(),
            (&mut dst as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut s as *mut u64).cast::<c_void>(),
            (&mut h as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
            (&mut m as *mut u32).cast::<c_void>(),
        ];
        let kernel = self.function("reorder_heads_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Grouped-Query Attention: query heads share key/value heads in contiguous groups.
    pub fn gqa_causal_attention(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        output: &mut CudaBuffer,
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        seq: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = batch
            .checked_mul(q_heads)
            .and_then(|n| n.checked_mul(seq))
            .ok_or_else(|| Error::new("Dimensiones GQA fuera de rango"))?;
        let rows = total;
        if rows == 0 { return Ok(()); }
        let mut q_arg = queries.pointer;
        let mut k_arg = keys.pointer;
        let mut v_arg = values.pointer;
        let mut o_arg = output.pointer;
        let mut b = batch as u64;
        let mut qh = q_heads as u64;
        let mut kvh = kv_heads as u64;
        let mut s = seq as u64;
        let mut d = head_dim as u64;
        let mut args = [
            (&mut q_arg as *mut u64).cast::<c_void>(),
            (&mut k_arg as *mut u64).cast::<c_void>(),
            (&mut v_arg as *mut u64).cast::<c_void>(),
            (&mut o_arg as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut qh as *mut u64).cast::<c_void>(),
            (&mut kvh as *mut u64).cast::<c_void>(),
            (&mut s as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("gqa_causal_attention_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    pub fn causal_attention(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        output: &mut CudaBuffer,
        batch: usize,
        heads: usize,
        seq: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(seq))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Dimensiones de atención fuera de rango"))?;
        let rows = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(seq))
            .ok_or_else(|| Error::new("Filas de atención fuera de rango"))?;
        if batch == 0
            || heads == 0
            || seq == 0
            || head_dim == 0
            || queries.len < total
            || keys.len < total
            || values.len < total
            || output.len < total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en atención causal CUDA",
            ));
        }
        self.validate_contexts(&[queries, keys, values, output], stream)?;
        let mut q = queries.pointer;
        let mut k = keys.pointer;
        let mut v = values.pointer;
        let mut o = output.pointer;
        let mut b = batch as u64;
        let mut h = heads as u64;
        let mut s = seq as u64;
        let mut d = head_dim as u64;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut o as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut h as *mut u64).cast::<c_void>(),
            (&mut s as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("causal_attention_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Convierte FP32 a BF16 con redondeo al par más cercano.
    pub fn f32_to_bf16(
        &self,
        input: &CudaBuffer,
        output: &CudaBf16Buffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if len == 0 || input.len < len || output.len < len {
            return Err(Error::new("Longitud incompatible en conversión FP32→BF16"));
        }
        if !Arc::ptr_eq(&self.context, &input.context)
            || !Arc::ptr_eq(&self.context, &output.context)
        {
            return Err(Error::new(
                "Los buffers de conversión deben pertenecer al mismo contexto CUDA",
            ));
        }
        if let Some(stream) = stream {
            if !Arc::ptr_eq(&self.context, &stream.context) {
                return Err(Error::new(
                    "El stream debe pertenecer al mismo contexto CUDA",
                ));
            }
        }
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut len_arg = u64::try_from(len).map_err(|_| Error::new("Longitud fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut len_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("f32_to_bf16")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Muestrea un token en GPU aplicando penalización, temperatura y top-k.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_token(
        &self,
        logits: &CudaBuffer,
        logit_offset: usize,
        context: &CudaBuffer,
        context_len: usize,
        penalty: f32,
        window: usize,
        temperature: f32,
        greedy: bool,
        top_k: usize,
        seed: u64,
        step: u64,
        vocab: usize,
        output: &mut CudaBuffer,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if vocab == 0
            || logit_offset
                .checked_add(vocab)
                .map_or(true, |end| end > logits.len)
            || context.len < context_len
            || output.len < 1
            || !temperature.is_finite()
            || temperature <= 0.0
            || !penalty.is_finite()
            || penalty < 1.0
            || top_k > 1024
        {
            return Err(Error::new("Parámetros incompatibles para sampling CUDA"));
        }
        self.validate_contexts(&[logits, context, output], stream)?;
        let mut logits_arg = logits.pointer;
        let mut offset_arg = u64::try_from(logit_offset)
            .map_err(|_| Error::new("Offset de logits fuera de rango"))?;
        let mut context_arg = context.pointer;
        let mut context_len_arg =
            u64::try_from(context_len).map_err(|_| Error::new("Contexto fuera de rango"))?;
        let mut penalty_arg = penalty;
        let mut window_arg =
            u64::try_from(window).map_err(|_| Error::new("Ventana fuera de rango"))?;
        let mut temperature_arg = temperature;
        let mut strategy_arg: i32 = if greedy { 0 } else { 1 };
        let mut top_k_arg = u64::try_from(top_k).map_err(|_| Error::new("top_k fuera de rango"))?;
        let mut seed_arg = seed;
        let mut step_arg = step;
        let mut vocab_arg =
            u64::try_from(vocab).map_err(|_| Error::new("Vocabulario fuera de rango"))?;
        let mut output_arg = output.pointer;
        let mut args = [
            (&mut logits_arg as *mut u64).cast::<c_void>(),
            (&mut offset_arg as *mut u64).cast::<c_void>(),
            (&mut context_arg as *mut u64).cast::<c_void>(),
            (&mut context_len_arg as *mut u64).cast::<c_void>(),
            (&mut penalty_arg as *mut f32).cast::<c_void>(),
            (&mut window_arg as *mut u64).cast::<c_void>(),
            (&mut temperature_arg as *mut f32).cast::<c_void>(),
            (&mut strategy_arg as *mut i32).cast::<c_void>(),
            (&mut top_k_arg as *mut u64).cast::<c_void>(),
            (&mut seed_arg as *mut u64).cast::<c_void>(),
            (&mut step_arg as *mut u64).cast::<c_void>(),
            (&mut vocab_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("sample_token_f32")?;
        unsafe { kernel.launch([1, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    pub fn softmax_rows(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones softmax fuera de rango"))?;
        if rows == 0 || columns == 0 || input.len < total || output.len < total {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en softmax CUDA",
            ));
        }
        self.validate_contexts(&[input, output], stream)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut rows_arg = u64::try_from(rows).map_err(|_| Error::new("Filas fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("softmax_rows_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(rows).map_err(|_| Error::new("Grid softmax fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    /// Entropía de la softmax por fila, escrita en un buffer de `rows` valores.
    pub fn softmax_entropy_rows(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones de entropía fuera de rango"))?;
        if rows == 0 || columns < 2 || input.len < total || output.len < rows {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en entropía CUDA",
            ));
        }
        self.validate_contexts(&[input, output], stream)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut rows_arg = u64::try_from(rows).map_err(|_| Error::new("Filas fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("softmax_entropy_rows_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(rows)
                        .map_err(|_| Error::new("Grid de entropía fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    /// Suma residual y LayerNorm en un solo lanzamiento por fila.
    /// Escribe la suma en `summed` y su normalización en `normalized`.
    pub fn add_layer_norm_rows(
        &self,
        residual: &CudaBuffer,
        added: &CudaBuffer,
        gamma: &CudaBuffer,
        beta: &CudaBuffer,
        summed: &mut CudaBuffer,
        normalized: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones add+LayerNorm fuera de rango"))?;
        if rows == 0
            || columns == 0
            || residual.len < total
            || added.len < total
            || summed.len < total
            || normalized.len < total
            || gamma.len < columns
            || beta.len < columns
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(Error::new(
                "Buffers, dimensiones o epsilon incompatibles en add+LayerNorm CUDA",
            ));
        }
        self.validate_contexts(&[residual, added, gamma, beta, summed, normalized], stream)?;
        let mut residual_arg = residual.pointer;
        let mut added_arg = added.pointer;
        let mut gamma_arg = gamma.pointer;
        let mut beta_arg = beta.pointer;
        let mut summed_arg = summed.pointer;
        let mut normalized_arg = normalized.pointer;
        let mut rows_arg = u64::try_from(rows).map_err(|_| Error::new("Filas fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas fuera de rango"))?;
        let mut epsilon_arg = epsilon;
        let mut args = [
            (&mut residual_arg as *mut u64).cast::<c_void>(),
            (&mut added_arg as *mut u64).cast::<c_void>(),
            (&mut gamma_arg as *mut u64).cast::<c_void>(),
            (&mut beta_arg as *mut u64).cast::<c_void>(),
            (&mut summed_arg as *mut u64).cast::<c_void>(),
            (&mut normalized_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
            (&mut epsilon_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("add_layer_norm_rows_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(rows)
                        .map_err(|_| Error::new("Grid add+LayerNorm fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    /// LayerNorm por fila: (x - mean) / sqrt(var + epsilon) * gamma + beta.
    pub fn layer_norm_rows(
        &self,
        input: &CudaBuffer,
        gamma: &CudaBuffer,
        beta: &CudaBuffer,
        output: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones LayerNorm fuera de rango"))?;
        if rows == 0
            || columns == 0
            || input.len < total
            || output.len < total
            || gamma.len < columns
            || beta.len < columns
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(Error::new(
                "Buffers, dimensiones o epsilon incompatibles en LayerNorm CUDA",
            ));
        }
        self.validate_contexts(&[input, gamma, beta, output], stream)?;
        let mut input_arg = input.pointer;
        let mut gamma_arg = gamma.pointer;
        let mut beta_arg = beta.pointer;
        let mut output_arg = output.pointer;
        let mut rows_arg = u64::try_from(rows).map_err(|_| Error::new("Filas fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas fuera de rango"))?;
        let mut epsilon_arg = epsilon;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut gamma_arg as *mut u64).cast::<c_void>(),
            (&mut beta_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
            (&mut epsilon_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("layer_norm_rows_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(rows).map_err(|_| Error::new("Grid LayerNorm fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    fn validate_contexts(
        &self,
        buffers: &[&CudaBuffer],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        for buffer in buffers {
            if !Arc::ptr_eq(&self.context, &buffer.context) {
                return Err(Error::new(
                    "Todos los buffers deben pertenecer al mismo contexto CUDA",
                ));
            }
        }
        if let Some(stream) = stream {
            if !Arc::ptr_eq(&self.context, &stream.context) {
                return Err(Error::new(
                    "El stream debe pertenecer al mismo contexto CUDA",
                ));
            }
        }
        Ok(())
    }

    /// Reducción FP32 a un escalar, usando un bloque y memoria compartida.
    pub fn reduce_sum(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if len == 0 {
            return Err(Error::new("No se puede reducir un vector vacío"));
        }
        self.validate_buffers(&[input, output], stream, len, true)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud CUDA fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("reduce_sum_f32")?;
        unsafe { kernel.launch([1, 1, 1], [256, 1, 1], 256 * 4, stream, &mut args) }
    }

    /// Actualiza parámetros y momentos con un único kernel AdamW por tensor.
    /// Los buffers permanecen residentes; no hay transferencias host/device.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_update(
        &self,
        parameter: &mut CudaBuffer,
        gradient: &CudaBuffer,
        first_moment: &mut CudaBuffer,
        second_moment: &mut CudaBuffer,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
        first_correction: f32,
        second_correction: f32,
        decay: bool,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let len = parameter.len;
        if len == 0 || gradient.len != len || first_moment.len != len || second_moment.len != len {
            return Err(Error::new("Buffers AdamW CUDA incompatibles"));
        }
        self.validate_buffers(
            &[parameter, gradient, first_moment, second_moment],
            stream,
            len,
            false,
        )?;
        let mut parameter_arg = parameter.pointer;
        let mut gradient_arg = gradient.pointer;
        let mut first_arg = first_moment.pointer;
        let mut second_arg = second_moment.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud AdamW fuera de rango"))?;
        let mut beta1_arg = beta1;
        let mut beta2_arg = beta2;
        let mut lr_arg = learning_rate;
        let mut epsilon_arg = epsilon;
        let mut decay_arg = weight_decay;
        let mut first_correction_arg = first_correction;
        let mut second_correction_arg = second_correction;
        let mut apply_decay_arg = u32::from(decay);
        let mut args = [
            (&mut parameter_arg as *mut u64).cast::<c_void>(),
            (&mut gradient_arg as *mut u64).cast::<c_void>(),
            (&mut first_arg as *mut u64).cast::<c_void>(),
            (&mut second_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
            (&mut beta1_arg as *mut f32).cast::<c_void>(),
            (&mut beta2_arg as *mut f32).cast::<c_void>(),
            (&mut lr_arg as *mut f32).cast::<c_void>(),
            (&mut epsilon_arg as *mut f32).cast::<c_void>(),
            (&mut decay_arg as *mut f32).cast::<c_void>(),
            (&mut first_correction_arg as *mut f32).cast::<c_void>(),
            (&mut second_correction_arg as *mut f32).cast::<c_void>(),
            (&mut apply_decay_arg as *mut u32).cast::<c_void>(),
        ];
        let kernel = self.function("adamw_update_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Rellena un buffer residente con un valor escalar.
    pub fn fill(
        &self,
        target: &mut CudaBuffer,
        value: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[target], stream, target.len, false)?;
        let len = target.len;
        let mut target_arg = target.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud fill fuera de rango"))?;
        let mut value_arg = value;
        let mut args = [
            (&mut target_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
            (&mut value_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("fill_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Suma un tensor residente sobre otro: target[i] += source[i].
    pub fn accumulate(
        &self,
        target: &mut CudaBuffer,
        source: &CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[target, source], stream, len, false)?;
        let mut target_arg = target.pointer;
        let mut source_arg = source.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud accumulate fuera de rango"))?;
        let mut args = [
            (&mut target_arg as *mut u64).cast::<c_void>(),
            (&mut source_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("accumulate_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Multiplica un buffer por un factor in situ (recorte de gradientes).
    pub fn scale_in_place(
        &self,
        target: &mut CudaBuffer,
        factor: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let len = target.len;
        self.validate_buffers(&[target], stream, len, false)?;
        let mut target_arg = target.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud scale fuera de rango"))?;
        let mut factor_arg = factor;
        let mut args = [
            (&mut target_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
            (&mut factor_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("scale_in_place_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Retropropaga la GELU exacta usada por el backend CPU.
    pub fn gelu_backward(
        &self,
        input: &CudaBuffer,
        gradient: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.validate_buffers(&[input, gradient, output], stream, len, false)?;
        let mut input_arg = input.pointer;
        let mut gradient_arg = gradient.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud GELU backward fuera de rango"))?;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut gradient_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("gelu_backward_f32")?;
        unsafe { kernel.launch([blocks_for(len)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Backward de LayerNorm por fila. Los gradientes de gamma/beta se acumulan
    /// con atomicAdd y deben haberse inicializado a cero por el llamador.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_backward(
        &self,
        input: &CudaBuffer,
        gamma: &CudaBuffer,
        gradient: &CudaBuffer,
        input_gradient: &mut CudaBuffer,
        gamma_gradient: &mut CudaBuffer,
        beta_gradient: &mut CudaBuffer,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones LayerNorm backward fuera de rango"))?;
        if rows == 0
            || columns == 0
            || input.len < total
            || gradient.len < total
            || input_gradient.len < total
            || gamma.len < columns
            || gamma_gradient.len < columns
            || beta_gradient.len < columns
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en LayerNorm backward CUDA",
            ));
        }
        self.validate_contexts(
            &[
                input,
                gamma,
                gradient,
                input_gradient,
                gamma_gradient,
                beta_gradient,
            ],
            stream,
        )?;
        let mut input_arg = input.pointer;
        let mut gamma_arg = gamma.pointer;
        let mut gradient_arg = gradient.pointer;
        let mut input_gradient_arg = input_gradient.pointer;
        let mut gamma_gradient_arg = gamma_gradient.pointer;
        let mut beta_gradient_arg = beta_gradient.pointer;
        let mut rows_arg = u64::try_from(rows).map_err(|_| Error::new("Filas fuera de rango"))?;
        let mut columns_arg =
            u64::try_from(columns).map_err(|_| Error::new("Columnas fuera de rango"))?;
        let mut epsilon_arg = epsilon;
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut gamma_arg as *mut u64).cast::<c_void>(),
            (&mut gradient_arg as *mut u64).cast::<c_void>(),
            (&mut input_gradient_arg as *mut u64).cast::<c_void>(),
            (&mut gamma_gradient_arg as *mut u64).cast::<c_void>(),
            (&mut beta_gradient_arg as *mut u64).cast::<c_void>(),
            (&mut rows_arg as *mut u64).cast::<c_void>(),
            (&mut columns_arg as *mut u64).cast::<c_void>(),
            (&mut epsilon_arg as *mut f32).cast::<c_void>(),
        ];
        let kernel = self.function("layer_norm_backward_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(rows)
                        .map_err(|_| Error::new("Grid LayerNorm backward fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    /// Backward de atención causal; probs se recalculan desde Q/K (no se guardan).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_attention_backward(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        gradient: &CudaBuffer,
        query_gradient: &mut CudaBuffer,
        key_gradient: &mut CudaBuffer,
        value_gradient: &mut CudaBuffer,
        batch: usize,
        heads: usize,
        seq: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let rows = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(seq))
            .ok_or_else(|| Error::new("Filas de atención backward fuera de rango"))?;
        let total = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new("Dimensiones de atención backward fuera de rango"))?;
        if batch == 0
            || heads == 0
            || seq == 0
            || head_dim == 0
            || queries.len < total
            || keys.len < total
            || values.len < total
            || gradient.len < total
            || query_gradient.len < total
            || key_gradient.len < total
            || value_gradient.len < total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en atención backward CUDA",
            ));
        }
        self.validate_contexts(
            &[
                queries,
                keys,
                values,
                gradient,
                query_gradient,
                key_gradient,
                value_gradient,
            ],
            stream,
        )?;
        let mut q = queries.pointer;
        let mut k = keys.pointer;
        let mut v = values.pointer;
        let mut g = gradient.pointer;
        let mut dq = query_gradient.pointer;
        let mut dk = key_gradient.pointer;
        let mut dv = value_gradient.pointer;
        let mut b = batch as u64;
        let mut h = heads as u64;
        let mut s = seq as u64;
        let mut d = head_dim as u64;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut g as *mut u64).cast::<c_void>(),
            (&mut dq as *mut u64).cast::<c_void>(),
            (&mut dk as *mut u64).cast::<c_void>(),
            (&mut dv as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut h as *mut u64).cast::<c_void>(),
            (&mut s as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("causal_attention_backward_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Backward de atención causal con GQA (Grouped Query Attention).
    /// Los gradientes de K/V se acumulan con atomicAdd desde múltiples query heads.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_causal_attention_backward(
        &self,
        queries: &CudaBuffer,
        keys: &CudaBuffer,
        values: &CudaBuffer,
        gradient: &CudaBuffer,
        query_gradient: &mut CudaBuffer,
        key_gradient: &mut CudaBuffer,
        value_gradient: &mut CudaBuffer,
        batch: usize,
        query_heads: usize,
        kv_heads: usize,
        seq: usize,
        head_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let rows = batch
            .checked_mul(query_heads)
            .and_then(|n| n.checked_mul(seq))
            .ok_or_else(|| Error::new("Filas de atención GQA backward fuera de rango"))?;
        let q_total = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new("Dimensiones Q de atención GQA backward fuera de rango"))?;
        let kv_total = batch
            .checked_mul(kv_heads)
            .and_then(|n| n.checked_mul(seq))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::new("Dimensiones KV de atención GQA backward fuera de rango"))?;
        if batch == 0
            || query_heads == 0
            || kv_heads == 0
            || seq == 0
            || head_dim == 0
            || queries.len < q_total
            || keys.len < kv_total
            || values.len < kv_total
            || gradient.len < q_total
            || query_gradient.len < q_total
            || key_gradient.len < kv_total
            || value_gradient.len < kv_total
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en atención GQA backward CUDA",
            ));
        }
        self.validate_contexts(
            &[
                queries,
                keys,
                values,
                gradient,
                query_gradient,
                key_gradient,
                value_gradient,
            ],
            stream,
        )?;
        let mut q = queries.pointer;
        let mut k = keys.pointer;
        let mut v = values.pointer;
        let mut g = gradient.pointer;
        let mut dq = query_gradient.pointer;
        let mut dk = key_gradient.pointer;
        let mut dv = value_gradient.pointer;
        let mut b = batch as u64;
        let mut qh = query_heads as u64;
        let mut kvh = kv_heads as u64;
        let mut s = seq as u64;
        let mut d = head_dim as u64;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut g as *mut u64).cast::<c_void>(),
            (&mut dq as *mut u64).cast::<c_void>(),
            (&mut dk as *mut u64).cast::<c_void>(),
            (&mut dv as *mut u64).cast::<c_void>(),
            (&mut b as *mut u64).cast::<c_void>(),
            (&mut qh as *mut u64).cast::<c_void>(),
            (&mut kvh as *mut u64).cast::<c_void>(),
            (&mut s as *mut u64).cast::<c_void>(),
            (&mut d as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("gqa_causal_attention_backward_f32")?;
        unsafe { kernel.launch([blocks_for(rows)?, 1, 1], [256, 1, 1], 0, stream, &mut args) }
    }

    /// Cross-entropy con máscara: escribe la pérdida por posición y dlogits.
    /// La pérdida ya viene dividida por el número de posiciones válidas.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy(
        &self,
        logits: &CudaBuffer,
        targets: &CudaBuffer,
        mask: Option<&CudaBuffer>,
        losses: &mut CudaBuffer,
        gradient: &mut CudaBuffer,
        positions: usize,
        vocab_size: usize,
        inverse_valid: f32,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total = positions
            .checked_mul(vocab_size)
            .ok_or_else(|| Error::new("Dimensiones cross-entropy fuera de rango"))?;
        if positions == 0
            || vocab_size == 0
            || logits.len < total
            || gradient.len < total
            || losses.len < positions
            || targets.len < positions
        {
            return Err(Error::new(
                "Buffers o dimensiones incompatibles en cross-entropy CUDA",
            ));
        }
        let mut buffers = vec![logits, targets, losses, gradient];
        if let Some(mask) = mask {
            if mask.len < positions {
                return Err(Error::new(
                    "Máscara demasiado pequeña en cross-entropy CUDA",
                ));
            }
            buffers.push(mask);
        }
        self.validate_contexts(&buffers, stream)?;
        let mut logits_arg = logits.pointer;
        let mut targets_arg = targets.pointer;
        let mut mask_arg = mask.map(|value| value.pointer).unwrap_or(0u64);
        let mut losses_arg = losses.pointer;
        let mut gradient_arg = gradient.pointer;
        let mut positions_arg =
            u64::try_from(positions).map_err(|_| Error::new("Posiciones fuera de rango"))?;
        let mut vocab_arg =
            u64::try_from(vocab_size).map_err(|_| Error::new("Vocabulario fuera de rango"))?;
        let mut inverse_valid_arg = inverse_valid;
        let mut apply_mask_arg = u32::from(mask.is_some());
        let mut args = [
            (&mut logits_arg as *mut u64).cast::<c_void>(),
            (&mut targets_arg as *mut u64).cast::<c_void>(),
            (&mut mask_arg as *mut u64).cast::<c_void>(),
            (&mut losses_arg as *mut u64).cast::<c_void>(),
            (&mut gradient_arg as *mut u64).cast::<c_void>(),
            (&mut positions_arg as *mut u64).cast::<c_void>(),
            (&mut vocab_arg as *mut u64).cast::<c_void>(),
            (&mut inverse_valid_arg as *mut f32).cast::<c_void>(),
            (&mut apply_mask_arg as *mut u32).cast::<c_void>(),
        ];
        let kernel = self.function("cross_entropy_f32")?;
        unsafe {
            kernel.launch(
                [
                    u32::try_from(positions)
                        .map_err(|_| Error::new("Grid cross-entropy fuera de rango"))?,
                    1,
                    1,
                ],
                [256, 1, 1],
                256 * 2 * 4,
                stream,
                &mut args,
            )
        }
    }

    /// Backward de embeddings token/posición mediante scatter-add atómico.
    pub fn embedding_backward(
        &self,
        context: &CudaContext,
        token_ids: &[u32],
        gradient: &CudaBuffer,
        token_gradient: &mut CudaBuffer,
        position_gradient: &mut CudaBuffer,
        token_count: usize,
        seq_len: usize,
        vocab_size: usize,
        embedding_dim: usize,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if token_ids.len() != token_count
            || token_count == 0
            || seq_len == 0
            || vocab_size == 0
            || embedding_dim == 0
        {
            return Err(Error::new(
                "Dimensiones inválidas en embedding backward CUDA",
            ));
        }
        if token_ids.iter().any(|&id| id as usize >= vocab_size) {
            return Err(Error::new(
                "Token ID fuera del vocabulario en embedding backward",
            ));
        }
        let total = token_count
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Dimensiones embedding backward fuera de rango"))?;
        if gradient.len < total
            || token_gradient.len < vocab_size * embedding_dim
            || position_gradient.len < seq_len * embedding_dim
        {
            return Err(Error::new(
                "Buffers demasiado pequeños en embedding backward CUDA",
            ));
        }
        let mut id_buffer = context.allocate_f32(token_count)?;
        let encoded: Vec<f32> = token_ids.iter().map(|id| f32::from_bits(*id)).collect();
        id_buffer.copy_from_host(&encoded)?;
        self.validate_contexts(&[gradient, token_gradient, position_gradient], stream)?;
        let mut ids_arg = id_buffer.pointer;
        let mut gradient_arg = gradient.pointer;
        let mut token_gradient_arg = token_gradient.pointer;
        let mut position_gradient_arg = position_gradient.pointer;
        let mut token_count_arg = token_count as u64;
        let mut seq_len_arg = seq_len as u64;
        let mut vocab_arg = vocab_size as u64;
        let mut dim_arg = embedding_dim as u64;
        let mut args = [
            (&mut ids_arg as *mut u64).cast::<c_void>(),
            (&mut gradient_arg as *mut u64).cast::<c_void>(),
            (&mut token_gradient_arg as *mut u64).cast::<c_void>(),
            (&mut position_gradient_arg as *mut u64).cast::<c_void>(),
            (&mut token_count_arg as *mut u64).cast::<c_void>(),
            (&mut seq_len_arg as *mut u64).cast::<c_void>(),
            (&mut vocab_arg as *mut u64).cast::<c_void>(),
            (&mut dim_arg as *mut u64).cast::<c_void>(),
        ];
        let kernel = self.function("embedding_backward_f32")?;
        unsafe {
            kernel.launch(
                [blocks_for(total)?, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args,
            )?;
        }
        // El buffer de IDs debe sobrevivir hasta que el kernel lo consuma.
        if let Some(stream) = stream {
            stream.synchronize()?;
        } else {
            context.synchronize()?;
        }
        Ok(())
    }

    /// Acumula la suma de cuadrados en el buffer escalar `output[0]`.
    pub fn reduce_sum_squares(
        &self,
        input: &CudaBuffer,
        output: &mut CudaBuffer,
        len: usize,
        accumulate: bool,
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        if len == 0 {
            return Err(Error::new("No se puede reducir un vector vacío"));
        }
        self.validate_buffers(&[input, output], stream, len, true)?;
        let mut input_arg = input.pointer;
        let mut output_arg = output.pointer;
        let mut n_arg =
            u64::try_from(len).map_err(|_| Error::new("Longitud CUDA fuera de rango"))?;
        let mut accumulate_arg = u32::from(accumulate);
        let mut args = [
            (&mut input_arg as *mut u64).cast::<c_void>(),
            (&mut output_arg as *mut u64).cast::<c_void>(),
            (&mut n_arg as *mut u64).cast::<c_void>(),
            (&mut accumulate_arg as *mut u32).cast::<c_void>(),
        ];
        let kernel = self.function("reduce_sum_squares_f32")?;
        unsafe { kernel.launch([1, 1, 1], [256, 1, 1], 256 * 4, stream, &mut args) }
    }

    fn validate_buffers(
        &self,
        buffers: &[&CudaBuffer],
        stream: Option<&CudaStream>,
        len: usize,
        scalar_output: bool,
    ) -> Result<()> {
        if len == 0 {
            return Err(Error::new(
                "La longitud de la operación CUDA debe ser mayor que cero",
            ));
        }
        for (index, buffer) in buffers.iter().enumerate() {
            if !Arc::ptr_eq(&self.context, &buffer.context) {
                return Err(Error::new(
                    "Todos los buffers deben pertenecer al mismo contexto CUDA",
                ));
            }
            let required = if scalar_output && index == buffers.len() - 1 {
                1
            } else {
                len
            };
            if buffer.len < required {
                return Err(Error::new(format!(
                    "Buffer CUDA {index} demasiado pequeño: {} < {required}",
                    buffer.len
                )));
            }
        }
        if let Some(stream) = stream {
            if !Arc::ptr_eq(&self.context, &stream.context) {
                return Err(Error::new(
                    "El stream debe pertenecer al mismo contexto CUDA",
                ));
            }
        }
        Ok(())
    }

    pub fn function<'module>(&'module self, name: &str) -> Result<CudaKernel<'module>> {
        let function = cached_function_handle(&self.functions, name, || {
            let c_name =
                CString::new(name).map_err(|_| Error::new("Nombre de kernel inválido"))?;
            self.context.make_current()?;
            let mut raw_function = std::ptr::null_mut();
            check_cuda(
                unsafe {
                    (self.context.api.module_get_function)(
                        &mut raw_function,
                        self.module.as_ptr(),
                        c_name.as_ptr(),
                    )
                },
                "cuModuleGetFunction",
            )?;
            NonNull::new(raw_function)
                .ok_or_else(|| Error::new("CUDA devolvió una función de kernel nula"))
        })?;
        Ok(CudaKernel {
            module: self,
            function,
        })
    }
}

impl Drop for CudaKernelModule {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            unsafe {
                (self.context.api.module_unload)(self.module.as_ptr());
            }
        }
    }
}

/// Función de kernel ligada a la vida de su módulo.
pub struct CudaKernel<'module> {
    module: &'module CudaKernelModule,
    function: NonNull<c_void>,
}

impl CudaKernel<'_> {
    /// Encola el kernel sin sincronizar.
    ///
    /// # Safety
    /// Debe existir un puntero por parámetro, cada uno debe apuntar a un valor
    /// con el tipo/tamaño ABI esperado, y los buffers deben vivir hasta terminar
    /// el trabajo encolado en el stream.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_memory_bytes: u32,
        stream: Option<&CudaStream>,
        arguments: &mut [*mut c_void],
    ) -> Result<()> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(Error::new(
                "Las dimensiones grid y block deben ser mayores que cero",
            ));
        }
        if let Some(stream) = stream {
            if !Arc::ptr_eq(&self.module.context, &stream.context) {
                return Err(Error::new(
                    "El stream y el kernel deben pertenecer al mismo contexto CUDA",
                ));
            }
        }
        self.module.context.make_current()?;
        let raw_stream = stream
            .map(|s| s.raw.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        check_cuda(
            (self.module.context.api.launch_kernel)(
                self.function.as_ptr(),
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_memory_bytes,
                raw_stream,
                arguments.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }
}

const BUILTIN_KERNELS: &str = r#"
extern "C" __global__ void embedding_lookup_f32(
    const unsigned int* token_ids, const float* table, float* output,
    unsigned long long token_count, unsigned long long vocab_size,
    unsigned long long embedding_dim
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = token_count * embedding_dim;
    if (index >= total) return;
    unsigned long long token_index = index / embedding_dim;
    unsigned long long column = index % embedding_dim;
    unsigned int token = token_ids[token_index];
    output[index] = token < vocab_size ? table[(unsigned long long)token * embedding_dim + column] : 0.0f;
}
extern "C" __global__ void add_position_embeddings_f32(
    const float* hidden, const float* positions, float* output,
    unsigned long long token_count, unsigned long long seq_len,
    unsigned long long embedding_dim
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = token_count * embedding_dim;
    if (index >= total) return;
    unsigned long long token_index = index / embedding_dim;
    unsigned long long column = index % embedding_dim;
    unsigned long long position = token_index % seq_len;
    output[index] = hidden[index] + positions[position * embedding_dim + column];
}
extern "C" __global__ void add_bias_last_dim_f32(
    const float* input, const float* bias, float* output,
    unsigned long long rows, unsigned long long columns
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * columns;
    if (index >= total) return;
    output[index] = input[index] + bias[index % columns];
}
extern "C" __global__ void gelu_erf_f32(
    const float* input, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = input[i];
    const float z = fabsf(x) * 0.7071067811865475f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float polynomial = (((((1.061405429f * t - 1.453152027f) * t)
        + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float erf_abs = 1.0f - polynomial * expf(-z * z);
    const float erf_value = x < 0.0f ? -erf_abs : erf_abs;
    output[i] = 0.5f * x * (1.0f + erf_value);
}
extern "C" __global__ void silu_f32(
    const float* input, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = input[i];
    const float s = 1.0f / (1.0f + expf(-x));
    output[i] = x * s;
}
extern "C" __global__ void silu_backward_f32(
    const float* input, const float* gradient, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = input[i];
    const float s = 1.0f / (1.0f + expf(-x));
    output[i] = gradient[i] * s * (1.0f + x * (1.0f - s));
}
extern "C" __global__ void elementwise_add_f32(
    const float* a, const float* b, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = a[i] + b[i];
}
extern "C" __global__ void elementwise_mul_f32(
    const float* a, const float* b, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = a[i] * b[i];
}
extern "C" __global__ void scale_f32(
    const float* input, float* output, unsigned long long n, float factor
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i] * factor;
}
extern "C" __global__ void reorder_heads_f32(
 const float* input,float* output,unsigned long long batch,unsigned long long seq,
 unsigned long long heads,unsigned long long head_dim,unsigned int merge) {
 unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
 unsigned long long total=batch*seq*heads*head_dim;
 if(i>=total)return;
 unsigned long long d=i%head_dim;
 unsigned long long token_head=i/head_dim;
 unsigned long long head,token,b;
 if(merge){
  head=token_head%heads; token=(token_head/heads)%seq; b=token_head/(heads*seq);
  unsigned long long src=(((b*heads+head)*seq+token)*head_dim+d);
  output[i]=input[src];
 } else {
  token=token_head%seq; head=(token_head/seq)%heads; b=token_head/(seq*heads);
  unsigned long long src=(((b*seq+token)*heads+head)*head_dim+d);
  output[i]=input[src];
 }
}
extern "C" __global__ void causal_attention_f32(
 const float* q,const float* k,const float* v,float* output,
 unsigned long long batch,unsigned long long heads,unsigned long long seq,unsigned long long head_dim) {
 unsigned long long row=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=batch*heads*seq)return;
 unsigned long long query=row%seq, base=(row/seq)*seq*head_dim, qo=base+query*head_dim;
 float scale=rsqrtf((float)head_dim), maximum=-3.402823466e+38F;
 for(unsigned long long key=0;key<=query;++key){
  unsigned long long ko=base+key*head_dim; float score=0.0f;
  for(unsigned long long d=0;d<head_dim;++d)score+=q[qo+d]*k[ko+d];
  maximum=fmaxf(maximum,score*scale);
 }
 float denominator=0.0f;
 for(unsigned long long key=0;key<=query;++key){
  unsigned long long ko=base+key*head_dim; float score=0.0f;
  for(unsigned long long d=0;d<head_dim;++d)score+=q[qo+d]*k[ko+d];
  denominator+=expf(score*scale-maximum);
 }
 for(unsigned long long d=0;d<head_dim;++d){
  float acc=0.0f;
  for(unsigned long long key=0;key<=query;++key){
   unsigned long long ko=base+key*head_dim; float score=0.0f;
   for(unsigned long long j=0;j<head_dim;++j)score+=q[qo+j]*k[ko+j];
   acc+=(expf(score*scale-maximum)/denominator)*v[ko+d];
  }
  output[qo+d]=acc;
 }
}
extern "C" __global__ void add_position_embeddings_offset_f32(
    const float* hidden, const float* positions, float* output,
    unsigned long long token_count, unsigned long long seq_len,
    unsigned long long embedding_dim, unsigned long long position_offset
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = token_count * embedding_dim;
    if (index >= total) return;
    unsigned long long token_index = index / embedding_dim;
    unsigned long long column = index % embedding_dim;
    unsigned long long position = position_offset + (token_index % seq_len);
    output[index] = hidden[index] + positions[position * embedding_dim + column];
}
extern "C" __global__ void append_kv_f32(
    const float* source, float* destination,
    unsigned long long batch, unsigned long long heads, unsigned long long tokens,
    unsigned long long capacity, unsigned long long head_dim, unsigned long long offset
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * heads * tokens * head_dim;
    if (index >= total) return;
    unsigned long long dimension = index % head_dim;
    unsigned long long token_global = index / head_dim;
    unsigned long long token_index = token_global % tokens;
    unsigned long long head_global = token_global / tokens;
    unsigned long long head = head_global % heads;
    unsigned long long batch_index = head_global / heads;
    unsigned long long destination_index =
        ((batch_index * heads + head) * capacity + offset + token_index) * head_dim + dimension;
    destination[destination_index] = source[index];
}

extern "C" __global__ void gqa_causal_attention_f32(
 const float* q,const float* k,const float* v,float* output,
 unsigned long long batch,unsigned long long q_heads,unsigned long long kv_heads,
 unsigned long long seq,unsigned long long head_dim) {
 unsigned long long row=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=batch*q_heads*seq)return;
 unsigned long long query=row%seq;
 unsigned long long qh=(row/seq)%q_heads;
 unsigned long long b=row/(seq*q_heads);
 unsigned long long kvh=qh/(q_heads/kv_heads);
 float scale=rsqrtf((float)head_dim), maximum=-3.402823466e+38F;
 for(unsigned long long key=0;key<=query;++key){
  unsigned long long kidx=((b*kv_heads+kvh)*seq+key)*head_dim;
  unsigned long long qidx=((b*q_heads+qh)*seq+query)*head_dim;
  float dot=0.0f;
  for(unsigned long long d=0;d<head_dim;++d){dot+=q[qidx+d]*k[kidx+d];}
  maximum=fmaxf(maximum,dot*scale);
 }
 float sum=0.0f;
 for(unsigned long long key=0;key<=query;++key){
  unsigned long long kidx=((b*kv_heads+kvh)*seq+key)*head_dim;
  unsigned long long qidx=((b*q_heads+qh)*seq+query)*head_dim;
  float dot=0.0f;
  for(unsigned long long d=0;d<head_dim;++d){dot+=q[qidx+d]*k[kidx+d];}
  sum+=expf(dot*scale-maximum);
 }
 unsigned long long oidx=((b*q_heads+qh)*seq+query)*head_dim;
 for(unsigned long long d=0;d<head_dim;++d){output[oidx+d]=0.0f;}
 for(unsigned long long key=0;key<=query;++key){
  unsigned long long kidx=((b*kv_heads+kvh)*seq+key)*head_dim;
  unsigned long long vidx=((b*kv_heads+kvh)*seq+key)*head_dim;
  unsigned long long qidx=((b*q_heads+qh)*seq+query)*head_dim;
  float dot=0.0f;
  for(unsigned long long d=0;d<head_dim;++d){dot+=q[qidx+d]*k[kidx+d];}
  float weight=expf(dot*scale-maximum)/sum;
  for(unsigned long long d=0;d<head_dim;++d){output[oidx+d]+=weight*v[vidx+d];}
 }
}

extern "C" __global__ void cached_attention_f32(
    const float* q, const float* k, const float* v, float* output,
    unsigned long long batch, unsigned long long heads, unsigned long long query_len,
    unsigned long long capacity, unsigned long long offset, unsigned long long head_dim
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch * heads * query_len) return;
    unsigned long long query = row % query_len;
    unsigned long long head_row = row / query_len;
    unsigned long long query_offset = (head_row * query_len + query) * head_dim;
    unsigned long long cache_base = head_row * capacity * head_dim;
    unsigned long long visible = offset + query;
    float scale = rsqrtf((float)head_dim);
    float maximum = -3.402823466e+38F;
    for (unsigned long long key = 0; key <= visible; ++key) {
        unsigned long long key_offset = cache_base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) score += q[query_offset + d] * k[key_offset + d];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (unsigned long long key = 0; key <= visible; ++key) {
        unsigned long long key_offset = cache_base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) score += q[query_offset + d] * k[key_offset + d];
        denominator += expf(score * scale - maximum);
    }
    for (unsigned long long d = 0; d < head_dim; ++d) {
        float accumulator = 0.0f;
        for (unsigned long long key = 0; key <= visible; ++key) {
            unsigned long long key_offset = cache_base + key * head_dim;
            float score = 0.0f;
            for (unsigned long long j = 0; j < head_dim; ++j) score += q[query_offset + j] * k[key_offset + j];
            accumulator += (expf(score * scale - maximum) / denominator) * v[key_offset + d];
        }
        output[query_offset + d] = accumulator;
    }
}
extern "C" __global__ void gqa_cached_attention_f32(
    const float* q, const float* k, const float* v, float* output,
    unsigned long long batch, unsigned long long q_heads, unsigned long long kv_heads,
    unsigned long long query_len, unsigned long long capacity,
    unsigned long long offset, unsigned long long head_dim
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch * q_heads * query_len) return;
    unsigned long long query = row % query_len;
    unsigned long long qh = (row / query_len) % q_heads;
    unsigned long long b = row / (query_len * q_heads);
    unsigned long long kvh = qh / (q_heads / kv_heads);
    unsigned long long visible = offset + query;
    unsigned long long q_offset = ((b * q_heads + qh) * query_len + query) * head_dim;
    float scale = rsqrtf((float)head_dim);
    float maximum = -3.402823466e+38F;
    for (unsigned long long key = 0; key <= visible; ++key) {
        unsigned long long k_offset = ((b * kv_heads + kvh) * capacity + key) * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) score += q[q_offset + d] * k[k_offset + d];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (unsigned long long key = 0; key <= visible; ++key) {
        unsigned long long k_offset = ((b * kv_heads + kvh) * capacity + key) * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) score += q[q_offset + d] * k[k_offset + d];
        denominator += expf(score * scale - maximum);
    }
    for (unsigned long long d = 0; d < head_dim; ++d) {
        float accumulator = 0.0f;
        for (unsigned long long key = 0; key <= visible; ++key) {
            unsigned long long k_offset = ((b * kv_heads + kvh) * capacity + key) * head_dim;
            float score = 0.0f;
            for (unsigned long long j = 0; j < head_dim; ++j) score += q[q_offset + j] * k[k_offset + j];
            accumulator += (expf(score * scale - maximum) / denominator) * v[k_offset + d];
        }
        output[q_offset + d] = accumulator;
    }
}
#define MYGPT_MAX_TOPK 1024
__device__ unsigned long long mygpt_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
__device__ float mygpt_repetition_logit(
    const float* logits, unsigned long long offset, unsigned int token,
    const unsigned int* context, unsigned long long context_len,
    unsigned long long window, float penalty
) {
    float value = logits[offset + token];
    if (penalty == 1.0f || context_len == 0) return value;
    unsigned long long first = (window != 0 && context_len > window) ? context_len - window : 0;
    for (unsigned long long i = first; i < context_len; ++i) {
        if (context[i] == token) {
            if (value > 0.0f) return value / penalty;
            if (value < 0.0f) return value * penalty;
            return value;
        }
    }
    return value;
}
extern "C" __global__ void f32_to_bf16(
    const float* input, unsigned short* output, unsigned long long len
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len) return;
    unsigned int bits = __float_as_uint(input[index]);
    unsigned int rounding = 0x7FFFu + ((bits >> 16) & 1u);
    bits += rounding;
    output[index] = (unsigned short)(bits >> 16);
}
extern "C" __global__ void sample_token_f32(
    const float* logits, unsigned long long logit_offset,
    const unsigned int* context, unsigned long long context_len,
    float penalty, unsigned long long window, float temperature,
    int strategy, unsigned long long top_k, unsigned long long seed,
    unsigned long long step, unsigned long long vocab, unsigned int* output
) {
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    __shared__ float s_value[256];
    __shared__ unsigned int s_index[256];
    __shared__ float s_sum[256];
    __shared__ float top_value[MYGPT_MAX_TOPK];
    __shared__ unsigned int top_index[MYGPT_MAX_TOPK];
    __shared__ unsigned int selected[MYGPT_MAX_TOPK];
    __shared__ float threshold;
    __shared__ float maximum_shared;
    __shared__ unsigned int chosen;

    unsigned long long chunk_start = (unsigned long long)tid * vocab / threads;
    unsigned long long chunk_end = (unsigned long long)(tid + 1) * vocab / threads;
    unsigned long long random_bits = mygpt_splitmix64(seed ^ (step * 0x9E3779B97F4A7C15ULL));
    float uniform = (float)((random_bits >> 11) * (1.0 / 9007199254740992.0));

    if (strategy == 1 && top_k == 0) {
        float local_max = -3.402823466e+38F;
        for (unsigned long long token = chunk_start; token < chunk_end; ++token) {
            float value = mygpt_repetition_logit(
                logits, logit_offset, (unsigned int)token, context, context_len, window, penalty);
            local_max = fmaxf(local_max, value);
        }
        s_value[tid] = local_max;
        __syncthreads();
        for (int stride = threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_value[tid] = fmaxf(s_value[tid], s_value[tid + stride]);
            __syncthreads();
        }
        maximum_shared = s_value[0];
        float local_sum = 0.0f;
        for (unsigned long long token = chunk_start; token < chunk_end; ++token) {
            float value = mygpt_repetition_logit(
                logits, logit_offset, (unsigned int)token, context, context_len, window, penalty);
            local_sum += expf((value - maximum_shared) / temperature);
        }
        s_sum[tid] = local_sum;
        __syncthreads();
        for (int stride = threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_sum[tid] += s_sum[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            float target = uniform * s_sum[0];
            float accumulated = 0.0f;
            unsigned long long block = 0;
            for (block = 0; block + 1 < (unsigned long long)threads; ++block) {
                if (target <= accumulated + s_sum[block]) break;
                accumulated += s_sum[block];
            }
            float remaining = target - accumulated;
            unsigned long long begin = block * vocab / threads;
            unsigned long long end = (block + 1) * vocab / threads;
            float running = 0.0f;
            unsigned int pick = (unsigned int)(vocab - 1);
            for (unsigned long long token = begin; token < end; ++token) {
                float value = mygpt_repetition_logit(
                    logits, logit_offset, (unsigned int)token, context, context_len, window, penalty);
                running += expf((value - maximum_shared) / temperature);
                if (remaining <= running) { pick = (unsigned int)token; break; }
            }
            output[0] = pick;
        }
        return;
    }

    unsigned long long k = (strategy == 0) ? 1 : top_k;
    if (k == 0) k = 1;
    if (k > MYGPT_MAX_TOPK) k = MYGPT_MAX_TOPK;
    if (k > vocab) k = vocab;
    if (tid == 0) {
        threshold = 3.402823466e+38F;
        chosen = 0;
    }
    __syncthreads();

    for (unsigned long long rank = 0; rank < k; ++rank) {
        float best = -3.402823466e+38F;
        unsigned int best_index = 0xFFFFFFFFu;
        for (unsigned long long token = chunk_start; token < chunk_end; ++token) {
            float value = mygpt_repetition_logit(
                logits, logit_offset, (unsigned int)token, context, context_len, window, penalty);
            bool skip = value > threshold;
            if (!skip && value == threshold) {
                for (unsigned long long j = 0; j < rank; ++j) {
                    if (selected[j] == (unsigned int)token) { skip = true; break; }
                }
            }
            if (!skip && (value > best || (value == best && (unsigned int)token < best_index))) {
                best = value;
                best_index = (unsigned int)token;
            }
        }
        s_value[tid] = best;
        s_index[tid] = best_index;
        __syncthreads();
        for (int stride = threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float other_value = s_value[tid + stride];
                unsigned int other_index = s_index[tid + stride];
                if (other_value > s_value[tid]
                    || (other_value == s_value[tid] && other_index < s_index[tid])) {
                    s_value[tid] = other_value;
                    s_index[tid] = other_index;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            top_value[rank] = s_value[0];
            top_index[rank] = s_index[0];
            selected[rank] = s_index[0];
            threshold = s_value[0];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (strategy == 0) {
            output[0] = top_index[0];
            return;
        }
        float maximum = top_value[0];
        float sum = 0.0f;
        for (unsigned long long i = 0; i < k; ++i) {
            top_value[i] = expf((top_value[i] - maximum) / temperature);
            sum += top_value[i];
        }
        float target = uniform * sum;
        float accumulated = 0.0f;
        unsigned int pick = top_index[k - 1];
        for (unsigned long long i = 0; i < k; ++i) {
            accumulated += top_value[i];
            if (target <= accumulated) { pick = top_index[i]; break; }
        }
        output[0] = pick;
    }
}
extern "C" __global__ void softmax_rows_f32(
    const float* input, float* output, unsigned long long rows, unsigned long long columns
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* maxima = shared;
    float* sums = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    float local_max = -3.402823466e+38F;
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        local_max = fmaxf(local_max, input[row * columns + col]);
    maxima[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    float row_max = maxima[0];
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float value = expf(input[row * columns + col] - row_max);
        output[row * columns + col] = value;
        local_sum += value;
    }
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float denominator = sums[0];
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        output[row * columns + col] /= denominator;
}
extern "C" __global__ void softmax_entropy_rows_f32(
    const float* input, float* output, unsigned long long rows, unsigned long long columns
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* maxima = shared;
    float* sums = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    float local_max = -3.402823466e+38F;
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        local_max = fmaxf(local_max, input[row * columns + col]);
    maxima[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    float row_max = maxima[0];
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        local_sum += expf(input[row * columns + col] - row_max);
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float denominator = sums[0];
    float local_weighted = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float shifted = input[row * columns + col] - row_max;
        local_weighted += (expf(shifted) / denominator) * shifted;
    }
    __syncthreads();
    sums[tid] = local_weighted;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) output[row] = logf(denominator) - sums[0];
}
extern "C" __global__ void layer_norm_rows_f32(
    const float* input, const float* gamma, const float* beta, float* output,
    unsigned long long rows, unsigned long long columns, float epsilon
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* sums = shared;
    float* squares = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        local_sum += input[row * columns + col];
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float mean = sums[0] / (float)columns;
    float local_variance = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float centered = input[row * columns + col] - mean;
        local_variance += centered * centered;
    }
    squares[tid] = local_variance;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) squares[tid] += squares[tid + stride];
        __syncthreads();
    }
    float variance = squares[0] / (float)columns;
    float inverse_std = rsqrtf(variance + epsilon);
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float normalized = (input[row * columns + col] - mean) * inverse_std;
        output[row * columns + col] = normalized * gamma[col] + beta[col];
    }
}
extern "C" __global__ void add_layer_norm_rows_f32(
    const float* residual, const float* added, const float* gamma,
    const float* beta, float* summed, float* normalized,
    unsigned long long rows, unsigned long long columns, float epsilon
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* sums = shared;
    float* squares = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float value = residual[row * columns + col] + added[row * columns + col];
        summed[row * columns + col] = value;
        local_sum += value;
    }
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float mean = sums[0] / (float)columns;
    float local_variance = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float centered = summed[row * columns + col] - mean;
        local_variance += centered * centered;
    }
    squares[tid] = local_variance;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) squares[tid] += squares[tid + stride];
        __syncthreads();
    }
    float variance = squares[0] / (float)columns;
    float inverse_std = rsqrtf(variance + epsilon);
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float value = summed[row * columns + col];
        float scale = (value - mean) * inverse_std;
        normalized[row * columns + col] = scale * gamma[col] + beta[col];
    }
}
extern "C" __global__ void reduce_sum_f32(
    const float* input, float* output, unsigned long long n
) {
    extern __shared__ float partial[];
    unsigned int tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned long long i = tid; i < n; i += blockDim.x) sum += input[i];
    partial[tid] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) output[0] = partial[0];
}
extern "C" __global__ void adamw_update_f32(
    float* parameter, const float* gradient, float* first_moment,
    float* second_moment, unsigned long long n, float beta1, float beta2,
    float learning_rate, float epsilon, float weight_decay,
    float first_correction, float second_correction, unsigned int apply_decay
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gradient[i];
    float first = beta1 * first_moment[i] + (1.0f - beta1) * g;
    float second = beta2 * second_moment[i] + (1.0f - beta2) * g * g;
    first_moment[i] = first;
    second_moment[i] = second;
    float corrected_first = first / first_correction;
    float corrected_second = second / second_correction;
    float value = parameter[i];
    float update = learning_rate * corrected_first / (sqrtf(corrected_second) + epsilon);
    if (apply_decay != 0u) update += learning_rate * weight_decay * value;
    parameter[i] = value - update;
}
extern "C" __global__ void fill_f32(float* data, unsigned long long n, float value) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = value;
}
extern "C" __global__ void accumulate_f32(
    float* target, const float* source, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) target[i] += source[i];
}
extern "C" __global__ void scale_in_place_f32(
    float* data, unsigned long long n, float factor
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] *= factor;
}
extern "C" __global__ void gelu_backward_f32(
    const float* input, const float* gradient, float* output, unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = input[i];
    const float z = fabsf(x) * 0.7071067811865475f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float polynomial = (((((1.061405429f * t - 1.453152027f) * t)
        + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float erf_abs = 1.0f - polynomial * expf(-z * z);
    const float erf_value = x < 0.0f ? -erf_abs : erf_abs;
    const float cdf = 0.5f * (1.0f + erf_value);
    const float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
    output[i] = gradient[i] * (cdf + x * pdf);
}
extern "C" __global__ void layer_norm_backward_f32(
    const float* input, const float* gamma, const float* gradient,
    float* input_gradient, float* gamma_gradient, float* beta_gradient,
    unsigned long long rows, unsigned long long columns, float epsilon
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* sums = shared;
    float* squares = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    const float* row_input = input + row * columns;
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x)
        local_sum += row_input[col];
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float mean = sums[0] / (float)columns;
    float local_variance = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float centered = row_input[col] - mean;
        local_variance += centered * centered;
    }
    squares[tid] = local_variance;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) squares[tid] += squares[tid + stride];
        __syncthreads();
    }
    float variance = squares[0] / (float)columns;
    float inverse_std = rsqrtf(variance + epsilon);
    // Reduce sum(dnorm) and sum(dnorm * normalized) for the input gradient.
    float local_gradient_sum = 0.0f;
    float local_normalized_sum = 0.0f;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float normalized = (row_input[col] - mean) * inverse_std;
        float dnorm = gradient[row * columns + col] * gamma[col];
        local_gradient_sum += dnorm;
        local_normalized_sum += dnorm * normalized;
        atomicAdd(gamma_gradient + col, gradient[row * columns + col] * normalized);
        atomicAdd(beta_gradient + col, gradient[row * columns + col]);
    }
    sums[tid] = local_gradient_sum;
    squares[tid] = local_normalized_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            squares[tid] += squares[tid + stride];
        }
        __syncthreads();
    }
    float gradient_sum = sums[0];
    float normalized_gradient_sum = squares[0];
    float inverse_columns = 1.0f / (float)columns;
    for (unsigned long long col = tid; col < columns; col += blockDim.x) {
        float normalized = (row_input[col] - mean) * inverse_std;
        float dnorm = gradient[row * columns + col] * gamma[col];
        input_gradient[row * columns + col] = inverse_std * inverse_columns
            * ((float)columns * dnorm - gradient_sum - normalized * normalized_gradient_sum);
    }
}
extern "C" __global__ void gqa_causal_attention_backward_f32(
    const float* q, const float* k, const float* v, const float* gradient,
    float* query_gradient, float* key_gradient, float* value_gradient,
    unsigned long long batch, unsigned long long query_heads,
    unsigned long long kv_heads, unsigned long long seq,
    unsigned long long head_dim
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch * query_heads * seq) return;
    unsigned long long query = row % seq;
    unsigned long long query_head = (row / seq) % query_heads;
    unsigned long long batch_idx = row / (seq * query_heads);
    // Map query head to KV head: kv_head = qh / (q_heads / kv_heads)
    unsigned long long kv_head = query_head / (query_heads / kv_heads);
    unsigned long long q_base = batch_idx * query_heads * seq * head_dim;
    unsigned long long kv_base = batch_idx * kv_heads * seq * head_dim;
    unsigned long long query_offset = q_base + query_head * seq * head_dim + query * head_dim;
    const float scale = rsqrtf((float)head_dim);
    float maximum = -3.402823466e+38F;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = kv_base + kv_head * seq * head_dim + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = kv_base + kv_head * seq * head_dim + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        denominator += expf(score * scale - maximum);
    }
    float weighted = 0.0f;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = kv_base + kv_head * seq * head_dim + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        float probability = expf(score * scale - maximum) / denominator;
        float probability_gradient = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            probability_gradient += gradient[query_offset + d] * v[key_offset + d];
        weighted += probability * probability_gradient;
    }
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = kv_base + kv_head * seq * head_dim + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        float probability = expf(score * scale - maximum) / denominator;
        float probability_gradient = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            probability_gradient += gradient[query_offset + d] * v[key_offset + d];
        float score_gradient = probability * (probability_gradient - weighted) * scale;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            query_gradient[query_offset + d] += score_gradient * k[key_offset + d];
            atomicAdd(key_gradient + key_offset + d, score_gradient * q[query_offset + d]);
            atomicAdd(value_gradient + key_offset + d, probability * gradient[query_offset + d]);
        }
    }
}
extern "C" __global__ void causal_attention_backward_f32(
    const float* q, const float* k, const float* v, const float* gradient,
    float* query_gradient, float* key_gradient, float* value_gradient,
    unsigned long long batch, unsigned long long heads,
    unsigned long long seq, unsigned long long head_dim
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch * heads * seq) return;
    unsigned long long query = row % seq;
    unsigned long long base = (row / seq) * seq * head_dim;
    unsigned long long query_offset = base + query * head_dim;
    const float scale = rsqrtf((float)head_dim);
    float maximum = -3.402823466e+38F;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        denominator += expf(score * scale - maximum);
    }
    // sum_key p[key] * dP[key] with dP[key] = dot(gradient[query], v[key]).
    float weighted = 0.0f;
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        float probability = expf(score * scale - maximum) / denominator;
        float probability_gradient = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            probability_gradient += gradient[query_offset + d] * v[key_offset + d];
        weighted += probability * probability_gradient;
    }
    for (unsigned long long key = 0; key <= query; ++key) {
        unsigned long long key_offset = base + key * head_dim;
        float score = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            score += q[query_offset + d] * k[key_offset + d];
        float probability = expf(score * scale - maximum) / denominator;
        float probability_gradient = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d)
            probability_gradient += gradient[query_offset + d] * v[key_offset + d];
        float score_gradient = probability * (probability_gradient - weighted) * scale;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            query_gradient[query_offset + d] += score_gradient * k[key_offset + d];
            atomicAdd(key_gradient + key_offset + d, score_gradient * q[query_offset + d]);
            atomicAdd(value_gradient + key_offset + d, probability * gradient[query_offset + d]);
        }
    }
}
extern "C" __global__ void cross_entropy_f32(
    const float* logits, const unsigned int* targets, const float* mask,
    float* losses, float* gradient, unsigned long long positions,
    unsigned long long vocab, float inverse_valid, unsigned int apply_mask
) {
    unsigned long long position = blockIdx.x;
    if (position >= positions) return;
    extern __shared__ float shared[];
    float* maxima = shared;
    float* sums = shared + blockDim.x;
    unsigned int tid = threadIdx.x;
    const float* row = logits + position * vocab;
    const bool valid = apply_mask == 0u || mask[position] != 0.0f;
    float local_max = -3.402823466e+38F;
    for (unsigned long long col = tid; col < vocab; col += blockDim.x)
        local_max = fmaxf(local_max, row[col]);
    maxima[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    float maximum = maxima[0];
    float local_sum = 0.0f;
    for (unsigned long long col = tid; col < vocab; col += blockDim.x)
        local_sum += expf(row[col] - maximum);
    sums[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float denominator = sums[0];
    if (tid == 0) {
        if (valid) {
            losses[position] = (maximum + logf(denominator) - row[targets[position]])
                * inverse_valid;
        } else {
            losses[position] = 0.0f;
        }
    }
    for (unsigned long long col = tid; col < vocab; col += blockDim.x) {
        if (!valid) {
            gradient[position * vocab + col] = 0.0f;
        } else {
            float probability = expf(row[col] - maximum) / denominator;
            float target_value = col == targets[position] ? 1.0f : 0.0f;
            gradient[position * vocab + col] = (probability - target_value) * inverse_valid;
        }
    }
}
extern "C" __global__ void embedding_backward_f32(
    const unsigned int* token_ids, const float* gradient, float* token_gradient,
    float* position_gradient, unsigned long long token_count,
    unsigned long long seq_len, unsigned long long vocab,
    unsigned long long embedding_dim
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = token_count * embedding_dim;
    if (index >= total) return;
    unsigned long long token_index = index / embedding_dim;
    unsigned long long column = index % embedding_dim;
    unsigned int token = token_ids[token_index];
    if (token >= vocab) return;
    float value = gradient[index];
    atomicAdd(token_gradient + (unsigned long long)token * embedding_dim + column, value);
    unsigned long long position = token_index % seq_len;
    atomicAdd(position_gradient + position * embedding_dim + column, value);
}
extern "C" __global__ void reduce_sum_squares_f32(
    const float* input, float* output, unsigned long long n, unsigned int accumulate
) {
    extern __shared__ float partial[];
    unsigned int tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned long long i = tid; i < n; i += blockDim.x)
        sum += input[i] * input[i];
    partial[tid] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) output[0] = (accumulate != 0u ? output[0] : 0.0f) + partial[0];
}
"#;

fn blocks_for(len: usize) -> Result<u32> {
    let blocks = len.div_ceil(256);
    u32::try_from(blocks).map_err(|_| Error::new("Grid CUDA fuera de rango"))
}

fn valid_architecture(value: &str) -> bool {
    value.strip_prefix("compute_").is_some_and(|suffix| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
    })
}

fn check_nvrtc(status: c_int, operation: &str) -> Result<()> {
    if status == NVRTC_SUCCESS {
        Ok(())
    } else {
        Err(Error::new(format!(
            "NVRTC: {operation} falló con código {status}"
        )))
    }
}
fn check_cuda(status: c_int, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::new(format!(
            "CUDA Driver API: {operation} falló con código {status}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::valid_architecture;

    #[test]
    fn validates_nvrtc_architecture_without_loading_runtime() {
        assert!(valid_architecture("compute_89"));
        assert!(valid_architecture("compute_120"));
        assert!(!valid_architecture("sm_89"));
        assert!(!valid_architecture("compute_"));
        assert!(!valid_architecture("compute_8x"));
    }
}


#[cfg(test)]
mod function_cache_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn resolves_each_kernel_name_once_per_module() {
        let cache = Mutex::new(HashMap::new());
        let lookups = AtomicUsize::new(0);
        let first = cached_function_handle(&cache, "example_kernel", || {
            lookups.fetch_add(1, Ordering::SeqCst);
            Ok(NonNull::new(1usize as *mut c_void).unwrap())
        })
        .unwrap();
        let second = cached_function_handle(&cache, "example_kernel", || {
            lookups.fetch_add(1, Ordering::SeqCst);
            Ok(NonNull::new(2usize as *mut c_void).unwrap())
        })
        .unwrap();

        assert_eq!(first, second);
        assert_eq!(lookups.load(Ordering::SeqCst), 1);
    }
}
