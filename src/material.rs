use crate::vec3::Vec3;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialType {
    Diffuse = 0,
    Metallic = 1,
    Dielectric = 2,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct Material {
    pub color: Vec3,
    pub roughness: f64,
    pub material_type: MaterialType,
    pub metallic: f64, // 0.0 = diffuse, 1.0 = fully metallic
    /// Radiance emitted by the surface (linear RGB, can exceed 1.0). Black = not a light.
    pub emissive: Vec3,
    /// Fraction of the non-metallic part that is glass-like (refracts) rather than diffuse:
    /// 0 = opaque, 1 = clear dielectric. glTF `KHR_materials_transmission`.
    pub transmission: f64,
    /// Index of refraction of the dielectric (glTF `KHR_materials_ior`, default 1.5).
    pub ior: f64,
    /// Thin-walled dielectric: light passes straight through without bending, as for a
    /// window pane modelled as a single sheet. glTF materials without `KHR_materials_volume`.
    pub thin_walled: bool,
    /// Clearcoat
    pub clearcoat: f64,
    pub clearcoat_roughness: f64,
}

/// Index of refraction of glass, and the glTF default.
pub const DEFAULT_IOR: f64 = 1.5;

#[allow(dead_code)]
impl Material {
    /// The same material, emitting `emissive` radiance.
    pub fn with_emissive(mut self, emissive: Vec3) -> Self {
        self.emissive = emissive;
        self
    }

    /// The same material, with a glass-like (refracting) part: `transmission` in [0, 1] of
    /// the non-metallic part, index of refraction `ior`. See [`Material::thin_walled`].
    pub fn with_transmission(mut self, transmission: f64, ior: f64, thin_walled: bool) -> Self {
        self.transmission = transmission.clamp(0.0, 1.0);
        self.ior = if ior.is_finite() && ior >= 1.0 {
            ior
        } else {
            DEFAULT_IOR
        };
        self.thin_walled = thin_walled;
        if self.transmission > 0.0 {
            self.material_type = MaterialType::Dielectric;
        }
        self
    }

    pub fn with_clearcoat(mut self, clearcoat: f64, roughness: f64) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self.clearcoat_roughness = roughness.clamp(0.0, 1.0);
        self
    }

    pub fn new(color: Vec3, roughness: f64) -> Self {
        Material {
            color,
            roughness,
            material_type: MaterialType::Diffuse,
            metallic: 0.0,
            emissive: Vec3::new(0.0, 0.0, 0.0),
            transmission: 0.0,
            ior: DEFAULT_IOR,
            thin_walled: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
        }
    }

    pub fn new_metallic(color: Vec3, roughness: f64) -> Self {
        Material {
            color,
            roughness,
            material_type: MaterialType::Metallic,
            metallic: 1.0,
            emissive: Vec3::new(0.0, 0.0, 0.0),
            transmission: 0.0,
            ior: DEFAULT_IOR,
            thin_walled: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
        }
    }

    pub fn new_dielectric(color: Vec3, roughness: f64) -> Self {
        Material {
            color,
            roughness,
            material_type: MaterialType::Dielectric,
            metallic: 0.0,
            emissive: Vec3::new(0.0, 0.0, 0.0),
            transmission: 1.0,
            ior: DEFAULT_IOR,
            thin_walled: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
        }
    }

    pub fn new_mixed(color: Vec3, roughness: f64, metallic: f64) -> Self {
        let material_type = if metallic > 0.5 {
            MaterialType::Metallic
        } else {
            MaterialType::Diffuse
        };
        Material {
            color,
            roughness,
            material_type,
            metallic: metallic.clamp(0.0, 1.0),
            emissive: Vec3::new(0.0, 0.0, 0.0),
            transmission: 0.0,
            ior: DEFAULT_IOR,
            thin_walled: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
        }
    }
}
