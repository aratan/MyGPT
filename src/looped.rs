//! Topología configurable Prelude/Core/Coda para el modelo GPT.
//!
//! Los segmentos son particiones contiguas de los bloques físicos existentes:
//! Prelude y Coda se ejecutan una vez; Core se reutiliza en cada ciclo.

use crate::error::{Error, Result};
use std::ops::Range;

/// Partición de los bloques físicos en Prelude, Core recurrente y Coda.
///
/// La configuración legacy equivale a Prelude=0, Core=todas las capas,
/// Coda=0. No crea ni duplica parámetros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopedTopology {
    prelude_layers: usize,
    core_layers: usize,
    coda_layers: usize,
}

impl LoopedTopology {
    /// Construye una topología y comprueba que cubre exactamente las capas.
    pub fn new(
        prelude_layers: usize,
        core_layers: usize,
        coda_layers: usize,
        physical_layers: usize,
    ) -> Result<Self> {
        let topology = Self {
            prelude_layers,
            core_layers,
            coda_layers,
        };
        topology.validate(physical_layers)?;
        Ok(topology)
    }

    /// Representación exacta del comportamiento recurrente anterior.
    pub fn legacy(physical_layers: usize) -> Result<Self> {
        Self::new(0, physical_layers, 0, physical_layers)
    }

    /// Valida la partición contra el número de bloques físicos del modelo.
    pub fn validate(&self, physical_layers: usize) -> Result<()> {
        if self.core_layers == 0 {
            return Err(Error::new(
                "Looped Transformer requiere al menos una capa Core",
            ));
        }
        let total = self
            .prelude_layers
            .checked_add(self.core_layers)
            .and_then(|value| value.checked_add(self.coda_layers))
            .ok_or_else(|| Error::new("La topología Prelude/Core/Coda excede usize"))?;
        if total != physical_layers {
            return Err(Error::new(format!(
                "Prelude/Core/Coda debe particionar exactamente {physical_layers} capas físicas; configuración recibida: {} + {} + {} = {total}",
                self.prelude_layers, self.core_layers, self.coda_layers
            )));
        }
        Ok(())
    }

    pub fn prelude_layers(&self) -> usize {
        self.prelude_layers
    }

    pub fn core_layers(&self) -> usize {
        self.core_layers
    }

    pub fn coda_layers(&self) -> usize {
        self.coda_layers
    }

    pub fn prelude_range(&self) -> Range<usize> {
        0..self.prelude_layers
    }

    pub fn core_range(&self) -> Range<usize> {
        self.prelude_layers..self.prelude_layers + self.core_layers
    }

    pub fn coda_range(&self) -> Range<usize> {
        let start = self.prelude_layers + self.core_layers;
        start..start + self.coda_layers
    }

    /// Número de aplicaciones lógicas de bloques para un número de ciclos.
    /// Cada ciclo ejecuta Core una vez; Prelude y Coda se ejecutan una vez.
    pub fn logical_layer_applications(&self, recurrent_cycles: usize) -> Result<usize> {
        if recurrent_cycles == 0 {
            return Err(Error::new(
                "El número de ciclos recurrentes debe ser mayor que cero",
            ));
        }
        self.prelude_layers
            .checked_add(
                self.core_layers
                    .checked_mul(recurrent_cycles)
                    .ok_or_else(|| {
                        Error::new("El número de aplicaciones lógicas excede usize")
                    })?,
            )
            .and_then(|value| value.checked_add(self.coda_layers))
            .ok_or_else(|| Error::new("El número de aplicaciones lógicas excede usize"))
    }
}

#[cfg(test)]
mod tests {
    use super::LoopedTopology;

    #[test]
    fn legacy_topology_repeats_the_entire_physical_stack() {
        let topology = LoopedTopology::legacy(8).unwrap();
        assert_eq!(topology.prelude_range(), 0..0);
        assert_eq!(topology.core_range(), 0..8);
        assert_eq!(topology.coda_range(), 8..8);
        assert_eq!(topology.logical_layer_applications(4).unwrap(), 32);
    }

    #[test]
    fn prelude_core_coda_are_contiguous_and_non_overlapping() {
        let topology = LoopedTopology::new(2, 3, 1, 6).unwrap();
        assert_eq!(topology.prelude_range(), 0..2);
        assert_eq!(topology.core_range(), 2..5);
        assert_eq!(topology.coda_range(), 5..6);
        assert_eq!(topology.logical_layer_applications(4).unwrap(), 15);
    }

    #[test]
    fn rejects_empty_core_and_incomplete_or_excessive_partitions() {
        assert!(LoopedTopology::new(2, 0, 2, 4).is_err());
        assert!(LoopedTopology::new(1, 2, 0, 4).is_err());
        assert!(LoopedTopology::new(usize::MAX, 1, 0, 4).is_err());
    }

    #[test]
    fn rejects_zero_recurrent_cycles() {
        let topology = LoopedTopology::legacy(2).unwrap();
        assert!(topology.logical_layer_applications(0).is_err());
    }
}
