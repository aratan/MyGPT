//! Selección explícita del dispositivo de cómputo.
//!
//! `auto` solo elige CUDA cuando el binario se compiló con `--features cuda`
//! y hay al menos un dispositivo utilizable; `cuda` falla de forma ruidosa si
//! no es posible. Nunca se sustituye CUDA por CPU en silencio cuando el
//! usuario pidió `cuda`.

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicePreference {
    Auto,
    Cpu,
    Cuda,
}

impl DevicePreference {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            _ => Err(Error::new(format!(
                "--device debe ser auto, cpu o cuda; recibido: {value}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
        }
    }
}

/// Resuelve la preferencia del usuario contra el soporte real del binario.
pub fn resolve(preference: DevicePreference) -> Result<Device> {
    match preference {
        DevicePreference::Cpu => Ok(Device::Cpu),
        DevicePreference::Auto => Ok(auto_device()),
        DevicePreference::Cuda => {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                if cuda_available() {
                    Ok(Device::Cuda)
                } else {
                    Err(Error::new(
                        "Se pidió --device cuda pero no hay un dispositivo CUDA utilizable",
                    ))
                }
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            {
                Err(Error::new(
                    "Se pidió --device cuda pero el binario no se compiló con --features cuda",
                ))
            }
        }
    }
}

fn auto_device() -> Device {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        if cuda_available() {
            return Device::Cuda;
        }
    }
    Device::Cpu
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn cuda_available() -> bool {
    use crate::cuda::CudaRuntime;
    match CudaRuntime::discover() {
        Ok(runtime) => runtime.device(0).is_ok(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{Device, DevicePreference};

    #[test]
    fn parses_supported_devices() {
        assert_eq!(
            DevicePreference::parse("auto").unwrap(),
            DevicePreference::Auto
        );
        assert_eq!(
            DevicePreference::parse("cpu").unwrap(),
            DevicePreference::Cpu
        );
        assert_eq!(
            DevicePreference::parse("cuda").unwrap(),
            DevicePreference::Cuda
        );
        assert!(DevicePreference::parse("gpu").is_err());
    }

    #[test]
    fn cpu_is_always_available() {
        assert_eq!(super::resolve(DevicePreference::Cpu).unwrap(), Device::Cpu);
    }

    #[test]
    fn explicit_cuda_never_falls_back_silently() {
        match super::resolve(DevicePreference::Cuda) {
            Ok(device) => assert_eq!(device, Device::Cuda),
            Err(error) => assert!(
                error.to_string().contains("cuda"),
                "mensaje inesperado: {error}"
            ),
        }
    }
}
