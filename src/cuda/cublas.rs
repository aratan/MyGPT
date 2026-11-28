//! Multiplicación FP32 con cuBLAS.
//!
//! La API acepta buffers row-major del motor CPU. Se invierten los operandos
//! y las dimensiones al llamar a SGEMM porque cuBLAS interpreta matrices
//! column-major. Puede usar el stream predeterminado o uno explícito asociado
//! mediante `CudaContext::create_blas_on_stream`.

use super::{dynamic, ContextInner, CudaBf16Buffer, CudaBuffer, CudaContext, Error, Result};
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

const CUBLAS_SUCCESS: c_int = 0;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_COMPUTE_32F: c_int = 0;
const CUBLAS_GEMM_DEFAULT: c_int = -1;

type CublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CublasDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type CublasSetStream = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type CublasGemmEx = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type CublasSgemm = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> c_int;

/// Handle cuBLAS ligado al contexto CUDA que lo creó.
pub struct CudaBlas<'stream> {
    context: Arc<ContextInner>,
    handle: NonNull<c_void>,
    _library: dynamic::Library,
    destroy: CublasDestroy,
    sgemm: CublasSgemm,
    gemm_ex: CublasGemmEx,
    // Keep the stream alive for at least as long as cuBLAS can enqueue work on it.
    _stream: Option<&'stream super::CudaStream>,
}

impl CudaContext {
    /// Carga cuBLAS dinámicamente y crea un handle para el stream predeterminado.
    pub fn create_blas(&self) -> Result<CudaBlas<'static>> {
        self.create_blas_internal(None)
    }

    /// Crea un handle cuBLAS asociado a un stream explícito.
    ///
    /// El handle conserva un préstamo del stream, impidiendo destruirlo antes
    /// de que deje de usarse cuBLAS. Los buffers deben seguir perteneciendo al
    /// mismo contexto.
    pub fn create_blas_on_stream<'stream>(
        &self,
        stream: &'stream super::CudaStream,
    ) -> Result<CudaBlas<'stream>> {
        if !Arc::ptr_eq(&self.inner, &stream.context) {
            return Err(Error::new(
                "El stream cuBLAS debe pertenecer al mismo contexto CUDA",
            ));
        }
        self.create_blas_internal(Some(stream))
    }

    fn create_blas_internal<'stream>(
        &self,
        stream: Option<&'stream super::CudaStream>,
    ) -> Result<CudaBlas<'stream>> {
        self.inner.make_current()?;
        let library = dynamic::Library::open_candidates(
            &["libcublas.so.12", "libcublas.so.13", "libcublas.so"],
            "No se pudo cargar libcublas. Instala el runtime cuBLAS compatible con el driver NVIDIA",
        )?;
        let create: CublasCreate = unsafe { library.symbol("cublasCreate_v2")? };
        let destroy: CublasDestroy = unsafe { library.symbol("cublasDestroy_v2")? };
        let set_stream: CublasSetStream = unsafe { library.symbol("cublasSetStream_v2")? };
        let sgemm: CublasSgemm = unsafe { library.symbol("cublasSgemm_v2")? };
        let gemm_ex: CublasGemmEx = unsafe { library.symbol("cublasGemmEx")? };

        let mut raw_handle = std::ptr::null_mut();
        check_cublas(unsafe { create(&mut raw_handle) }, "cublasCreate_v2")?;
        let handle =
            NonNull::new(raw_handle).ok_or_else(|| Error::new("cuBLAS devolvió un handle nulo"))?;

        if let Some(stream) = stream {
            let status = unsafe { set_stream(handle.as_ptr(), stream.raw.as_ptr()) };
            if let Err(error) = check_cublas(status, "cublasSetStream_v2") {
                unsafe {
                    destroy(handle.as_ptr());
                }
                return Err(error);
            }
        }

        Ok(CudaBlas {
            context: Arc::clone(&self.inner),
            handle,
            _library: library,
            destroy,
            sgemm,
            gemm_ex,
            _stream: stream,
        })
    }
}

impl CudaBlas<'_> {
    /// Calcula C = A × B para matrices FP32 row-major.
    ///
    /// Dimensiones: A=[rows, inner], B=[inner, columns], C=[rows, columns].
    /// No copia buffers a RAM ni sincroniza automáticamente.
    pub fn matmul_row_major(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> Result<()> {
        self.matmul_row_major_stored(a, b, c, rows, inner, inner, columns, false, false)
    }

    /// Multiplica matrices row-major permitiendo transponer operandos.
    ///
    /// `a_shape` y `b_shape` son las formas almacenadas; la multiplicación usa
    /// `A^T` si `transpose_a` y `B^T` si `transpose_b`. Permite calcular
    /// `dX = dY · W^T` y `dW = X^T · dY` sin materializar transposiciones.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_row_major_stored(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        a_rows: usize,
        a_columns: usize,
        b_rows: usize,
        b_columns: usize,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<()> {
        let (logical_a_rows, logical_a_columns) = if transpose_a {
            (a_columns, a_rows)
        } else {
            (a_rows, a_columns)
        };
        let (logical_b_rows, logical_b_columns) = if transpose_b {
            (b_columns, b_rows)
        } else {
            (b_rows, b_columns)
        };
        let rows = logical_a_rows;
        let inner = logical_a_columns;
        let columns = logical_b_columns;
        if rows == 0 || inner == 0 || columns == 0 || logical_b_rows != inner {
            return Err(Error::new(
                "Dimensiones incompatibles en matmul CUDA con transposición",
            ));
        }
        let a_len = a_rows
            .checked_mul(a_columns)
            .ok_or_else(|| Error::new("Dimensiones de A fuera de rango"))?;
        let b_len = b_rows
            .checked_mul(b_columns)
            .ok_or_else(|| Error::new("Dimensiones de B fuera de rango"))?;
        let c_len = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones de C fuera de rango"))?;
        if a.len() != a_len || b.len() != b_len || c.len() != c_len {
            return Err(Error::new(format!(
                "Tamaños incompatibles en matmul CUDA: A={} (esperado {}), B={} (esperado {}), C={} (esperado {})",
                a.len(), a_len, b.len(), b_len, c.len(), c_len
            )));
        }
        if !Arc::ptr_eq(&self.context, &a.context)
            || !Arc::ptr_eq(&self.context, &b.context)
            || !Arc::ptr_eq(&self.context, &c.context)
        {
            return Err(Error::new(
                "Todos los buffers de matmul deben pertenecer al mismo contexto CUDA",
            ));
        }
        if [rows, columns, inner]
            .iter()
            .any(|&value| value > c_int::MAX as usize)
        {
            return Err(Error::new(
                "Dimensiones de matmul superan el límite de cuBLAS",
            ));
        }
        let op_b = if transpose_b {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        let op_a = if transpose_a {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        self.context.make_current()?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // La memoria row-major de A es A^T column-major y la de B es B^T.
        // C_row[m,n] = C_col^T[n,m] = B'^T · A'^T, y cuBLAS usa B primero.
        let status = unsafe {
            (self.sgemm)(
                self.handle.as_ptr(),
                op_b,
                op_a,
                columns as c_int,
                rows as c_int,
                inner as c_int,
                &alpha,
                b.pointer as *const f32,
                b_columns as c_int,
                a.pointer as *const f32,
                a_columns as c_int,
                &beta,
                c.pointer as *mut f32,
                columns as c_int,
            )
        };
        check_cublas(status, "cublasSgemm_v2")
    }

    /// BF16 × BF16 con acumulación FP32 y salida FP32, row-major.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bf16_row_major_stored(
        &self,
        a: &CudaBf16Buffer,
        b: &CudaBf16Buffer,
        c: &mut CudaBuffer,
        a_rows: usize,
        a_columns: usize,
        b_rows: usize,
        b_columns: usize,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<()> {
        let (logical_a_rows, logical_a_columns) = if transpose_a {
            (a_columns, a_rows)
        } else {
            (a_rows, a_columns)
        };
        let (logical_b_rows, logical_b_columns) = if transpose_b {
            (b_columns, b_rows)
        } else {
            (b_rows, b_columns)
        };
        let rows = logical_a_rows;
        let inner = logical_a_columns;
        let columns = logical_b_columns;
        if rows == 0 || inner == 0 || columns == 0 || logical_b_rows != inner {
            return Err(Error::new(
                "Dimensiones incompatibles en matmul BF16 con transposición",
            ));
        }
        let a_len = a_rows
            .checked_mul(a_columns)
            .ok_or_else(|| Error::new("Dimensiones de A fuera de rango"))?;
        let b_len = b_rows
            .checked_mul(b_columns)
            .ok_or_else(|| Error::new("Dimensiones de B fuera de rango"))?;
        let c_len = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::new("Dimensiones de C fuera de rango"))?;
        if a.len() != a_len || b.len() != b_len || c.len() != c_len {
            return Err(Error::new(format!(
                "Tamaños incompatibles en matmul BF16: A={} (esperado {}), B={} (esperado {}), C={} (esperado {})",
                a.len(), a_len, b.len(), b_len, c.len(), c_len
            )));
        }
        if !Arc::ptr_eq(&self.context, &a.context)
            || !Arc::ptr_eq(&self.context, &b.context)
            || !Arc::ptr_eq(&self.context, &c.context)
        {
            return Err(Error::new(
                "Todos los buffers de matmul BF16 deben pertenecer al mismo contexto CUDA",
            ));
        }
        if [rows, columns, inner]
            .iter()
            .any(|&value| value > c_int::MAX as usize)
        {
            return Err(Error::new(
                "Dimensiones de matmul BF16 superan el límite de cuBLAS",
            ));
        }
        let op_b = if transpose_b {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        let op_a = if transpose_a {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        self.context.make_current()?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let status = unsafe {
            (self.gemm_ex)(
                self.handle.as_ptr(),
                op_b,
                op_a,
                columns as c_int,
                rows as c_int,
                inner as c_int,
                (&alpha as *const f32).cast::<c_void>(),
                b.pointer as *const c_void,
                CUDA_R_16BF,
                b_columns as c_int,
                a.pointer as *const c_void,
                CUDA_R_16BF,
                a_columns as c_int,
                (&beta as *const f32).cast::<c_void>(),
                c.pointer as *mut c_void,
                CUDA_R_32F,
                columns as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check_cublas(status, "cublasGemmEx")
    }
}

impl Drop for CudaBlas<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            unsafe {
                (self.destroy)(self.handle.as_ptr());
            }
        }
    }
}

fn check_cublas(status: c_int, operation: &str) -> Result<()> {
    if status == CUBLAS_SUCCESS {
        Ok(())
    } else {
        Err(Error::new(format!(
            "cuBLAS: {operation} falló con código {status}"
        )))
    }
}
