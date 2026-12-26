//! Reader and writer for the core k-Wave C++ HDF5 input/output schema (`cpp_*` workflow).
//!
//! Covers the core datasets exchanged with `kspaceFirstOrder-OMP` /
//! `kspaceFirstOrder-CUDA` (`c0`, `rho0`, `dx`, `dy`, `dz`, `dt`, `Nt`,
//! `p_source_input`, `sensor_mask_index`, `p_final`, `p_max`) using
//! `consus-hdf5`.
//!
//! # Layout Convention
//!
//! Following k-Wave / MATLAB (`kwave.utils.io.write_matrix`), HDF5 stores
//! dataspace dimensions in C (row-major) order while k-Wave arrays are
//! indexed in Fortran (column-major) order:
//! - A 3-D array with logical shape `[nx, ny, nz]` is stored with HDF5
//!   dataspace shape `[nz, ny, nx]` and element `(i, j, k)` at linear offset
//!   `i + nx * (j + ny * k)` (equivalently C-order `(k, j, i)`).
//! - A 2-D array with logical shape `[nrows, ncols]` is stored with HDF5
//!   dataspace shape `[ncols, nrows]` (and `[1, ncols, nrows]` is also accepted
//!   on read) with element `(r, c)` at linear offset `r + nrows * c`.
//! - `sensor_mask_index` stores **1-based** linear indices in `1..=nx * ny * nz`.
//! - Root attributes `file_type` (`"input"` / `"output"`), `major_version`
//!   (`"1"`), and `minor_version` (`"2"`) are written as fixed-length ASCII
//!   strings.
//! - Dataset attributes `domain_type` (`"real"`) and `data_type` (`"float"`
//!   for floating-point datasets, `"long"` for `uint64` datasets) are written
//!   as fixed-length ASCII strings matching `kwave.utils.io.write_matrix`.
//!
//! # Interoperability
//!
//! Files produced here are valid HDF5 v2 files written via
//! `consus_hdf5::file::writer::Hdf5FileBuilder`. Empirically verified against
//! `h5py 3.16.0` / HDF5 `2.0.0`:
//! - `h5py` reads files written by [`write_kwave_input`] and
//!   [`write_kwave_output`] with exact `[nz, ny, nx]` / `[ncols, nrows]`
//!   dataspace shapes, values, root attributes, and dataset-level
//!   `domain_type` / `data_type` attributes.
//! - [`read_kwave_input`] reads `h5py`-generated files with `libver='earliest'`,
//!   `libver='latest'`, and chunked 3-D datasets, including k-Wave's
//!   `[1, 1, 1]` scalars, `[1, nt, n_src]` sources, and `[1, 1, n]` masks.
//! - Note: this module preserves lossless `f64` values for its public API;
//!   `kwave.utils.io.write_matrix` / `kspaceFirstOrder-OMP` expect `f32`
//!   datasets with rank-3 `[1, 1, 1]` / `[1, ncols, nrows]` / `[1, 1, n]`
//!   shapes.
//! - Arbitrary nested `h5py` group layouts (e.g., `phantom_hdf5` tracked in
//!   `crates/kwavers-python/tests/test_bindings_surface.py`) are outside this
//!   module's flat root-level schema.

use consus_core::{decode_to_f64, decode_to_u64, ByteOrder, Datatype, Shape, StringEncoding};
use consus_hdf5::dataset::StorageLayout;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps, Hdf5FileBuilder};
use consus_hdf5::file::Hdf5File;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, Array3};
use std::num::NonZeroUsize;
use std::path::Path;

pub const DATASET_C0: &str = "c0";
pub const DATASET_RHO0: &str = "rho0";
pub const DATASET_DX: &str = "dx";
pub const DATASET_DY: &str = "dy";
pub const DATASET_DZ: &str = "dz";
pub const DATASET_DT: &str = "dt";
pub const DATASET_NT: &str = "Nt";
pub const DATASET_P_SOURCE_INPUT: &str = "p_source_input";
pub const DATASET_SENSOR_MASK_INDEX: &str = "sensor_mask_index";
pub const DATASET_P_FINAL: &str = "p_final";
pub const DATASET_P_MAX: &str = "p_max";

pub const ATTR_FILE_TYPE: &str = "file_type";
pub const ATTR_MAJOR_VERSION: &str = "major_version";
pub const ATTR_MINOR_VERSION: &str = "minor_version";
pub const ATTR_DOMAIN_TYPE: &str = "domain_type";
pub const ATTR_DATA_TYPE: &str = "data_type";
pub const KWAVE_FILE_TYPE_INPUT: &str = "input";
pub const KWAVE_FILE_TYPE_OUTPUT: &str = "output";
pub const KWAVE_FILE_MAJOR_VERSION: &str = "1";
pub const KWAVE_FILE_MINOR_VERSION: &str = "2";
pub const KWAVE_DOMAIN_TYPE_REAL: &str = "real";
pub const KWAVE_DATA_TYPE_FLOAT: &str = "float";
pub const KWAVE_DATA_TYPE_LONG: &str = "long";

/// Core k-Wave C++ HDF5 input file datasets.
#[derive(Clone, Debug, PartialEq)]
pub struct KWaveCppInput {
    /// Sound speed field `[nx, ny, nz]` in m/s (finite, strictly positive).
    pub c0: Array3<f64>,
    /// Density field `[nx, ny, nz]` in kg/m^3 (finite, strictly positive).
    pub rho0: Array3<f64>,
    /// Grid spacing along x in m (finite, strictly positive).
    pub dx: f64,
    /// Grid spacing along y in m (finite, strictly positive).
    pub dy: f64,
    /// Grid spacing along z in m (finite, strictly positive).
    pub dz: f64,
    /// Time step in s (finite, strictly positive).
    pub dt: f64,
    /// Number of time steps (strictly positive).
    pub nt: u64,
    /// Optional pressure source time series `[n_src, nt]` in Pa (finite values).
    pub p_source_input: Option<Array2<f64>>,
    /// Optional 1-based linear sensor indices in `1..=nx * ny * nz`.
    pub sensor_mask_index: Option<Vec<u64>>,
}

/// Core k-Wave C++ HDF5 output file datasets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KWaveCppOutput {
    /// Optional final pressure field `[nx, ny, nz]` in Pa (finite values).
    pub p_final: Option<Array3<f64>>,
    /// Optional maximum pressure field `[nx, ny, nz]` in Pa (finite values).
    pub p_max: Option<Array3<f64>>,
}

/// Write a [`KWaveCppInput`] to an HDF5 file at `path`.
///
/// # Errors
/// Returns an error if validation fails, HDF5 encoding fails, or writing the file fails.
pub fn write_kwave_input<P: AsRef<Path>>(path: P, input: &KWaveCppInput) -> KwaversResult<()> {
    validate_input(input)?;

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    add_kwave_root_attributes(&mut builder, KWAVE_FILE_TYPE_INPUT)?;
    let dcpl = DatasetCreationProps::default();
    let f64_dt = f64_datatype();
    let u64_dt = u64_datatype();
    let scalar_shape = Shape::scalar();

    add_array3_f64(&mut builder, DATASET_C0, &input.c0, &f64_dt, &dcpl)?;
    add_array3_f64(&mut builder, DATASET_RHO0, &input.rho0, &f64_dt, &dcpl)?;

    for (name, value) in [
        (DATASET_DX, input.dx),
        (DATASET_DY, input.dy),
        (DATASET_DZ, input.dz),
        (DATASET_DT, input.dt),
    ] {
        add_dataset_with_kwave_attrs(
            &mut builder,
            name,
            &f64_dt,
            &scalar_shape,
            &value.to_le_bytes(),
            &dcpl,
            KWAVE_DATA_TYPE_FLOAT,
        )?;
    }

    add_dataset_with_kwave_attrs(
        &mut builder,
        DATASET_NT,
        &u64_dt,
        &scalar_shape,
        &input.nt.to_le_bytes(),
        &dcpl,
        KWAVE_DATA_TYPE_LONG,
    )?;

    if let Some(p_source) = &input.p_source_input {
        add_array2_f64(
            &mut builder,
            DATASET_P_SOURCE_INPUT,
            p_source,
            &f64_dt,
            &dcpl,
        )?;
    }

    if let Some(mask) = &input.sensor_mask_index {
        let shape = Shape::fixed(&[mask.len()]);
        let raw: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
        add_dataset_with_kwave_attrs(
            &mut builder,
            DATASET_SENSOR_MASK_INDEX,
            &u64_dt,
            &shape,
            &raw,
            &dcpl,
            KWAVE_DATA_TYPE_LONG,
        )?;
    }

    write_builder(path, builder)
}

/// Read a [`KWaveCppInput`] from an HDF5 file at `path`.
///
/// # Errors
/// Returns an error if the file cannot be opened, a required dataset is missing,
/// a dataset has an incompatible shape or datatype, or validation fails.
pub fn read_kwave_input<P: AsRef<Path>>(path: P) -> KwaversResult<KWaveCppInput> {
    let hdf5 = open_hdf5(path)?;

    let c0 = read_required_array3_f64(&hdf5, DATASET_C0)?;
    let rho0 = read_required_array3_f64(&hdf5, DATASET_RHO0)?;
    let dx = read_required_scalar_f64(&hdf5, DATASET_DX)?;
    let dy = read_required_scalar_f64(&hdf5, DATASET_DY)?;
    let dz = read_required_scalar_f64(&hdf5, DATASET_DZ)?;
    let dt = read_required_scalar_f64(&hdf5, DATASET_DT)?;
    let nt = read_required_scalar_u64(&hdf5, DATASET_NT)?;
    let p_source_input = read_optional_array2_f64(&hdf5, DATASET_P_SOURCE_INPUT)?;
    let sensor_mask_index = read_optional_vec_u64(&hdf5, DATASET_SENSOR_MASK_INDEX)?;

    let input = KWaveCppInput {
        c0,
        rho0,
        dx,
        dy,
        dz,
        dt,
        nt,
        p_source_input,
        sensor_mask_index,
    };
    validate_input(&input)?;
    Ok(input)
}

/// Write a [`KWaveCppOutput`] to an HDF5 file at `path`.
///
/// # Errors
/// Returns an error if validation fails, HDF5 encoding fails, or writing the file fails.
pub fn write_kwave_output<P: AsRef<Path>>(path: P, output: &KWaveCppOutput) -> KwaversResult<()> {
    validate_output(output)?;

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    add_kwave_root_attributes(&mut builder, KWAVE_FILE_TYPE_OUTPUT)?;
    let dcpl = DatasetCreationProps::default();
    let f64_dt = f64_datatype();

    if let Some(p_final) = &output.p_final {
        add_array3_f64(&mut builder, DATASET_P_FINAL, p_final, &f64_dt, &dcpl)?;
    }
    if let Some(p_max) = &output.p_max {
        add_array3_f64(&mut builder, DATASET_P_MAX, p_max, &f64_dt, &dcpl)?;
    }

    write_builder(path, builder)
}

/// Read a [`KWaveCppOutput`] from an HDF5 file at `path`.
///
/// # Errors
/// Returns an error if the file cannot be opened, a present dataset has an
/// incompatible shape or datatype, or validation fails.
pub fn read_kwave_output<P: AsRef<Path>>(path: P) -> KwaversResult<KWaveCppOutput> {
    let hdf5 = open_hdf5(path)?;

    let p_final = read_optional_array3_f64(&hdf5, DATASET_P_FINAL)?;
    let p_max = read_optional_array3_f64(&hdf5, DATASET_P_MAX)?;

    let output = KWaveCppOutput { p_final, p_max };
    validate_output(&output)?;
    Ok(output)
}

fn validate_input(input: &KWaveCppInput) -> KwaversResult<()> {
    let c0_dim = input.c0.shape();
    if c0_dim[0] == 0 || c0_dim[1] == 0 || c0_dim[2] == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "{DATASET_C0} dimensions must be nonzero, got {c0_dim:?}"
        )));
    }
    if input.rho0.shape() != c0_dim {
        return Err(KwaversError::DimensionMismatch(format!(
            "{DATASET_RHO0} dimensions {:?} do not match {DATASET_C0} dimensions {c0_dim:?}",
            input.rho0.shape()
        )));
    }

    validate_positive_finite_field(DATASET_C0, &input.c0)?;
    validate_positive_finite_field(DATASET_RHO0, &input.rho0)?;
    validate_positive_finite_scalar(DATASET_DX, input.dx)?;
    validate_positive_finite_scalar(DATASET_DY, input.dy)?;
    validate_positive_finite_scalar(DATASET_DZ, input.dz)?;
    validate_positive_finite_scalar(DATASET_DT, input.dt)?;

    if input.nt == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "{DATASET_NT} must be strictly positive, got 0"
        )));
    }

    if let Some(p_source) = &input.p_source_input {
        let shape = p_source.shape();
        if shape[0] == 0 || shape[1] == 0 {
            return Err(KwaversError::InvalidInput(format!(
                "{DATASET_P_SOURCE_INPUT} dimensions must be nonzero, got {shape:?}"
            )));
        }
        let n_time = u64::try_from(shape[1]).map_err(|_| {
            KwaversError::InvalidInput(format!(
                "{DATASET_P_SOURCE_INPUT} time dimension {} overflowed u64",
                shape[1]
            ))
        })?;
        if n_time > input.nt {
            return Err(KwaversError::DimensionMismatch(format!(
                "{DATASET_P_SOURCE_INPUT} time length {n_time} exceeds {DATASET_NT} ({})",
                input.nt
            )));
        }
        if let Some(&bad) = p_source.iter().find(|v| !v.is_finite()) {
            return Err(KwaversError::InvalidInput(format!(
                "{DATASET_P_SOURCE_INPUT} must contain finite values, got {bad}"
            )));
        }
    }

    if let Some(mask) = &input.sensor_mask_index {
        if mask.is_empty() {
            return Err(KwaversError::InvalidInput(format!(
                "{DATASET_SENSOR_MASK_INDEX} must not be empty"
            )));
        }
        let n_cells = (c0_dim[0] as u64)
            .checked_mul(c0_dim[1] as u64)
            .and_then(|v| v.checked_mul(c0_dim[2] as u64))
            .ok_or_else(|| {
                KwaversError::InvalidInput("grid cell count overflowed u64".to_owned())
            })?;
        if let Some(&idx) = mask.iter().find(|&&i| i == 0 || i > n_cells) {
            return Err(KwaversError::InvalidInput(format!(
                "{DATASET_SENSOR_MASK_INDEX} entry {idx} is out of 1-based range 1..={n_cells}"
            )));
        }
    }

    Ok(())
}

fn validate_output(output: &KWaveCppOutput) -> KwaversResult<()> {
    if let Some(p_final) = &output.p_final {
        validate_finite_field(DATASET_P_FINAL, p_final)?;
    }
    if let Some(p_max) = &output.p_max {
        validate_finite_field(DATASET_P_MAX, p_max)?;
    }
    if let (Some(p_final), Some(p_max)) = (&output.p_final, &output.p_max) {
        if p_final.shape() != p_max.shape() {
            return Err(KwaversError::DimensionMismatch(format!(
                "{DATASET_P_MAX} dimensions {:?} do not match {DATASET_P_FINAL} dimensions {:?}",
                p_max.shape(),
                p_final.shape()
            )));
        }
    }
    Ok(())
}

fn validate_positive_finite_scalar(name: &str, value: f64) -> KwaversResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "{name} must be positive and finite, got {value}"
        )));
    }
    Ok(())
}

fn validate_positive_finite_field(name: &str, field: &Array3<f64>) -> KwaversResult<()> {
    if let Some(&bad) = field.iter().find(|v| !v.is_finite() || **v <= 0.0) {
        return Err(KwaversError::InvalidInput(format!(
            "{name} values must be positive and finite, got {bad}"
        )));
    }
    Ok(())
}

fn validate_finite_field(name: &str, field: &Array3<f64>) -> KwaversResult<()> {
    let dim = field.shape();
    if dim[0] == 0 || dim[1] == 0 || dim[2] == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "{name} dimensions must be nonzero, got {dim:?}"
        )));
    }
    if let Some(&bad) = field.iter().find(|v| !v.is_finite()) {
        return Err(KwaversError::InvalidInput(format!(
            "{name} values must be finite, got {bad}"
        )));
    }
    Ok(())
}

fn f64_datatype() -> Datatype {
    Datatype::Float {
        bits: NonZeroUsize::new(64).expect("64 is non-zero"),
        byte_order: ByteOrder::LittleEndian,
    }
}

fn u64_datatype() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(64).expect("64 is non-zero"),
        byte_order: ByteOrder::LittleEndian,
        signed: false,
    }
}

fn add_kwave_root_attributes(builder: &mut Hdf5FileBuilder, file_type: &str) -> KwaversResult<()> {
    for (name, value) in [
        (ATTR_FILE_TYPE, file_type),
        (ATTR_MAJOR_VERSION, KWAVE_FILE_MAJOR_VERSION),
        (ATTR_MINOR_VERSION, KWAVE_FILE_MINOR_VERSION),
    ] {
        let dt = Datatype::FixedString {
            length: value.len(),
            encoding: StringEncoding::Ascii,
        };
        builder
            .add_root_attribute(name, &dt, &Shape::scalar(), value.as_bytes())
            .map_err(|err| hdf5_err(format!("write root attribute '{name}' failed"), err))?;
    }
    Ok(())
}

fn add_dataset_with_kwave_attrs(
    builder: &mut Hdf5FileBuilder,
    name: &str,
    dt: &Datatype,
    shape: &Shape,
    raw: &[u8],
    dcpl: &DatasetCreationProps,
    data_type: &str,
) -> KwaversResult<()> {
    let scalar = Shape::scalar();
    let domain_dt = Datatype::FixedString {
        length: KWAVE_DOMAIN_TYPE_REAL.len(),
        encoding: StringEncoding::Ascii,
    };
    let data_type_dt = Datatype::FixedString {
        length: data_type.len(),
        encoding: StringEncoding::Ascii,
    };
    let attrs = [
        (
            ATTR_DOMAIN_TYPE,
            &domain_dt,
            &scalar,
            KWAVE_DOMAIN_TYPE_REAL.as_bytes(),
        ),
        (ATTR_DATA_TYPE, &data_type_dt, &scalar, data_type.as_bytes()),
    ];
    builder
        .add_dataset_with_attributes(name, dt, shape, raw, dcpl, &attrs)
        .map_err(|err| hdf5_err(format!("write dataset '{name}' failed"), err))?;
    Ok(())
}

fn add_array3_f64(
    builder: &mut Hdf5FileBuilder,
    name: &str,
    array: &Array3<f64>,
    dt: &Datatype,
    dcpl: &DatasetCreationProps,
) -> KwaversResult<()> {
    let [nx, ny, nz] = array.shape();
    // HDF5 dataspace is C-order: reversed [nz, ny, nx] matches Fortran-order [nx, ny, nz] bytes.
    let shape = Shape::fixed(&[nz, ny, nx]);
    let capacity = checked_byte_count(&[nx, ny, nz], std::mem::size_of::<f64>(), name)?;
    let mut raw = Vec::with_capacity(capacity);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                raw.extend_from_slice(&array[[i, j, k]].to_le_bytes());
            }
        }
    }
    add_dataset_with_kwave_attrs(builder, name, dt, &shape, &raw, dcpl, KWAVE_DATA_TYPE_FLOAT)
}

fn add_array2_f64(
    builder: &mut Hdf5FileBuilder,
    name: &str,
    array: &Array2<f64>,
    dt: &Datatype,
    dcpl: &DatasetCreationProps,
) -> KwaversResult<()> {
    let [nrows, ncols] = array.shape();
    // HDF5 dataspace is C-order: reversed [ncols, nrows] matches Fortran-order [nrows, ncols] bytes.
    let shape = Shape::fixed(&[ncols, nrows]);
    let capacity = checked_byte_count(&[nrows, ncols], std::mem::size_of::<f64>(), name)?;
    let mut raw = Vec::with_capacity(capacity);
    for c in 0..ncols {
        for r in 0..nrows {
            raw.extend_from_slice(&array[[r, c]].to_le_bytes());
        }
    }
    add_dataset_with_kwave_attrs(builder, name, dt, &shape, &raw, dcpl, KWAVE_DATA_TYPE_FLOAT)
}

fn write_builder<P: AsRef<Path>>(path: P, builder: Hdf5FileBuilder) -> KwaversResult<()> {
    let bytes = builder
        .finish()
        .map_err(|err| hdf5_err("HDF5 finalize failed".to_owned(), err))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn open_hdf5<P: AsRef<Path>>(path: P) -> KwaversResult<Hdf5File<std::fs::File>> {
    let file = std::fs::File::open(path)?;
    Hdf5File::open(file).map_err(|err| hdf5_err("HDF5 open failed".to_owned(), err))
}

fn checked_element_count(dims: &[usize], name: &str) -> KwaversResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| KwaversError::InvalidInput(format!("element count overflow for '{name}'")))
}

fn checked_byte_count(dims: &[usize], elem_size: usize, name: &str) -> KwaversResult<usize> {
    checked_element_count(dims, name)?
        .checked_mul(elem_size)
        .ok_or_else(|| KwaversError::InvalidInput(format!("byte count overflow for '{name}'")))
}

fn decode_non_negative_u64(name: &str, raw: &[u8], dt: &Datatype) -> KwaversResult<Vec<u64>> {
    if let Datatype::Integer {
        bits,
        signed: true,
        byte_order,
    } = dt
    {
        let width = bits.get() / 8;
        if width == 0 || !matches!(bits.get(), 8 | 16 | 32 | 64) {
            return Err(KwaversError::InvalidInput(format!(
                "decode '{name}' failed: unsupported signed integer width {bits}"
            )));
        }
        if raw.len() % width != 0 {
            return Err(KwaversError::InvalidInput(format!(
                "decode '{name}' failed: buffer length {} is not a multiple of element size {width}",
                raw.len()
            )));
        }
        for chunk in raw.chunks_exact(width) {
            let sign_byte = match byte_order {
                ByteOrder::LittleEndian => chunk[width - 1],
                ByteOrder::BigEndian => chunk[0],
            };
            if (sign_byte & 0x80) != 0 {
                return Err(KwaversError::InvalidInput(format!(
                    "dataset '{name}' must contain non-negative integers"
                )));
            }
        }
    }
    decode_to_u64(raw, dt).map_err(|err| hdf5_err(format!("decode '{name}' failed"), err))
}

fn open_optional_dataset<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<Option<u64>> {
    let path = format!("/{name}");
    match hdf5.open_path(&path) {
        Ok(addr) => Ok(Some(addr)),
        Err(consus_core::Error::NotFound { .. }) => Ok(None),
        Err(err) => Err(hdf5_err(format!("lookup dataset '{path}' failed"), err)),
    }
}

fn read_dataset<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<(Vec<usize>, Datatype, Vec<u8>)> {
    let path = format!("/{name}");
    let addr = hdf5
        .open_path(&path)
        .map_err(|err| hdf5_err(format!("missing or unreadable dataset '{path}'"), err))?;
    read_dataset_at(hdf5, &path, addr)
}

fn read_dataset_at<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    path: &str,
    addr: u64,
) -> KwaversResult<(Vec<usize>, Datatype, Vec<u8>)> {
    let dataset = hdf5
        .dataset_at(addr)
        .map_err(|err| hdf5_err(format!("dataset metadata failed for '{path}'"), err))?;
    let dims = dataset.shape.current_dims().to_vec();
    let raw = match dataset.layout {
        StorageLayout::Contiguous => {
            let data_addr = dataset.data_address.ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "contiguous HDF5 dataset '{path}' has no data address"
                ))
            })?;
            let elem_size = dataset.datatype.element_size().ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "variable-length datatype unsupported for '{path}': {:?}",
                    dataset.datatype
                ))
            })?;
            let total_bytes = checked_byte_count(&dims, elem_size, path)?;
            let mut raw = vec![0u8; total_bytes];
            hdf5.read_contiguous_dataset_bytes(data_addr, 0, &mut raw)
                .map_err(|err| hdf5_err(format!("read contiguous '{path}' failed"), err))?;
            raw
        }
        StorageLayout::Chunked => hdf5
            .read_chunked_dataset_all_bytes(addr)
            .map_err(|err| hdf5_err(format!("read chunked '{path}' failed"), err))?,
        other => {
            return Err(KwaversError::InvalidInput(format!(
                "unsupported HDF5 storage layout for '{path}': {other:?}"
            )));
        }
    };
    Ok((dims, dataset.datatype, raw))
}

fn read_required_scalar_f64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<f64> {
    let (dims, dt, raw) = read_dataset(hdf5, name)?;
    let values =
        decode_to_f64(&raw, &dt).map_err(|err| hdf5_err(format!("decode '{name}' failed"), err))?;
    if values.len() != 1 || !(dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1])
    {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' must be scalar, got dims {dims:?} ({} elements)",
            values.len()
        )));
    }
    Ok(values[0])
}

fn read_required_scalar_u64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<u64> {
    let (dims, dt, raw) = read_dataset(hdf5, name)?;
    let values = decode_non_negative_u64(name, &raw, &dt)?;
    if values.len() != 1 || !(dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1])
    {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' must be scalar, got dims {dims:?} ({} elements)",
            values.len()
        )));
    }
    Ok(values[0])
}

fn read_required_array3_f64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<Array3<f64>> {
    let (dims, dt, raw) = read_dataset(hdf5, name)?;
    decode_array3_f64(name, &dims, &dt, &raw)
}

fn decode_array3_f64(
    name: &str,
    dims: &[usize],
    dt: &Datatype,
    raw: &[u8],
) -> KwaversResult<Array3<f64>> {
    if dims.len() != 3 || dims.contains(&0) {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' must be non-empty rank-3 array, got dims {dims:?}"
        )));
    }
    // HDF5 dataspace is [nz, ny, nx] (C-order); convert back to logical [nx, ny, nz].
    let (nx, ny, nz) = (dims[2], dims[1], dims[0]);
    let expected = checked_element_count(&[nx, ny, nz], name)?;
    let values =
        decode_to_f64(raw, dt).map_err(|err| hdf5_err(format!("decode '{name}' failed"), err))?;
    if values.len() != expected {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' element count {} does not match dims {dims:?}",
            values.len()
        )));
    }
    Ok(Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
        values[i + nx * (j + ny * k)]
    }))
}

fn read_optional_array3_f64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<Option<Array3<f64>>> {
    let Some(addr) = open_optional_dataset(hdf5, name)? else {
        return Ok(None);
    };
    let path = format!("/{name}");
    let (dims, dt, raw) = read_dataset_at(hdf5, &path, addr)?;
    decode_array3_f64(name, &dims, &dt, &raw).map(Some)
}

fn read_optional_array2_f64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<Option<Array2<f64>>> {
    let Some(addr) = open_optional_dataset(hdf5, name)? else {
        return Ok(None);
    };
    let path = format!("/{name}");
    let (dims, dt, raw) = read_dataset_at(hdf5, &path, addr)?;
    let (nrows, ncols) = match dims.as_slice() {
        [nt] => (1, *nt),
        // HDF5 dataspace is [ncols, nrows] (or k-Wave's [1, ncols, nrows]).
        [c, r] | [1, c, r] => (*r, *c),
        _ => {
            return Err(KwaversError::DimensionMismatch(format!(
                "dataset '{name}' must be rank-1, rank-2, or [1, nt, n_src] rank-3, got dims {dims:?}"
            )));
        }
    };
    if nrows == 0 || ncols == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "dataset '{name}' dimensions must be nonzero, got dims {dims:?}"
        )));
    }
    let expected = checked_element_count(&[nrows, ncols], name)?;
    let values =
        decode_to_f64(&raw, &dt).map_err(|err| hdf5_err(format!("decode '{name}' failed"), err))?;
    if values.len() != expected {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' element count {} does not match dims {dims:?}",
            values.len()
        )));
    }
    Ok(Some(Array2::from_shape_fn((nrows, ncols), |[r, c]| {
        values[r + nrows * c]
    })))
}

fn read_optional_vec_u64<R: consus_io::ReadAt + Sync>(
    hdf5: &Hdf5File<R>,
    name: &str,
) -> KwaversResult<Option<Vec<u64>>> {
    let Some(addr) = open_optional_dataset(hdf5, name)? else {
        return Ok(None);
    };
    let path = format!("/{name}");
    let (dims, dt, raw) = read_dataset_at(hdf5, &path, addr)?;
    let expected = match dims.as_slice() {
        [n] if *n > 0 => *n,
        [1, n] | [n, 1] if *n > 0 => *n,
        [1, 1, n] | [1, n, 1] | [n, 1, 1] if *n > 0 => *n,
        _ => {
            return Err(KwaversError::DimensionMismatch(format!(
                "dataset '{name}' must be non-empty 1-D (or singleton-2-D/3-D), got dims {dims:?}"
            )));
        }
    };
    let values = decode_non_negative_u64(name, &raw, &dt)?;
    if values.len() != expected {
        return Err(KwaversError::DimensionMismatch(format!(
            "dataset '{name}' element count {} does not match dims {dims:?}",
            values.len()
        )));
    }
    Ok(Some(values))
}

fn hdf5_err(context: String, err: impl std::fmt::Display) -> KwaversError {
    KwaversError::InvalidInput(format!("{context}: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use consus_hdf5::property_list::DatasetLayout;

    fn sample_input() -> KWaveCppInput {
        let c0 = Array3::from_shape_fn((2, 3, 4), |[i, j, k]| {
            1500.0 + i as f64 + 10.0 * j as f64 + 100.0 * k as f64
        });
        let rho0 = Array3::from_shape_fn((2, 3, 4), |[i, j, k]| {
            1000.0 + 2.0 * i as f64 + 20.0 * j as f64 + 200.0 * k as f64
        });
        let p_source_input =
            Array2::from_shape_fn((2, 5), |[r, c]| (r as f64 + 1.0) * 1.0e5 * (c as f64 + 0.5));
        let sensor_mask_index = vec![1, 7, 15, 24];

        KWaveCppInput {
            c0,
            rho0,
            dx: 1.0e-3,
            dy: 2.0e-3,
            dz: 3.0e-3,
            dt: 1.0e-7,
            nt: 5,
            p_source_input: Some(p_source_input),
            sensor_mask_index: Some(sensor_mask_index),
        }
    }

    #[test]
    fn round_trip_full_input_preserves_fortran_order_and_all_fields() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let input = sample_input();

        write_kwave_input(&path, &input).expect("write input");

        // Verify raw HDF5 dataspace dimensions follow k-Wave C-order reversal [nz, ny, nx].
        let hdf5 = open_hdf5(&path).expect("open raw");
        let c0_ds = hdf5
            .dataset_at(hdf5.open_path("/c0").expect("c0 path"))
            .expect("c0 metadata");
        assert_eq!(c0_ds.shape.current_dims().as_slice(), &[4, 3, 2]);
        let p_src_ds = hdf5
            .dataset_at(
                hdf5.open_path("/p_source_input")
                    .expect("p_source_input path"),
            )
            .expect("p_source_input metadata");
        assert_eq!(p_src_ds.shape.current_dims().as_slice(), &[5, 2]);

        let root_addr = hdf5.open_path("/").expect("root path");
        let root_attrs = hdf5.attributes_at(root_addr).expect("root attributes");
        let attr_str = |name: &str| {
            let attr = root_attrs
                .iter()
                .find(|a| a.name == name)
                .unwrap_or_else(|| panic!("missing root attribute '{name}'"));
            String::from_utf8(attr.raw_data.clone())
                .expect("utf8")
                .trim_end_matches('\0')
                .to_owned()
        };
        assert_eq!(attr_str(ATTR_FILE_TYPE), KWAVE_FILE_TYPE_INPUT);
        assert_eq!(attr_str(ATTR_MAJOR_VERSION), KWAVE_FILE_MAJOR_VERSION);
        assert_eq!(attr_str(ATTR_MINOR_VERSION), KWAVE_FILE_MINOR_VERSION);

        let ds_attr_str = |ds_path: &str, name: &str| {
            let addr = hdf5.open_path(ds_path).expect("dataset path");
            let attrs = hdf5.attributes_at(addr).expect("dataset attributes");
            let attr = attrs
                .iter()
                .find(|a| a.name == name)
                .unwrap_or_else(|| panic!("missing attribute '{name}' on '{ds_path}'"));
            String::from_utf8(attr.raw_data.clone())
                .expect("utf8")
                .trim_end_matches('\0')
                .to_owned()
        };
        for ds_path in [
            "/c0",
            "/rho0",
            "/dx",
            "/dy",
            "/dz",
            "/dt",
            "/p_source_input",
        ] {
            assert_eq!(
                ds_attr_str(ds_path, ATTR_DOMAIN_TYPE),
                KWAVE_DOMAIN_TYPE_REAL
            );
            assert_eq!(ds_attr_str(ds_path, ATTR_DATA_TYPE), KWAVE_DATA_TYPE_FLOAT);
        }
        for ds_path in ["/Nt", "/sensor_mask_index"] {
            assert_eq!(
                ds_attr_str(ds_path, ATTR_DOMAIN_TYPE),
                KWAVE_DOMAIN_TYPE_REAL
            );
            assert_eq!(ds_attr_str(ds_path, ATTR_DATA_TYPE), KWAVE_DATA_TYPE_LONG);
        }

        let loaded = read_kwave_input(&path).expect("read input");
        assert_eq!(loaded, input);
    }

    #[test]
    fn round_trip_minimal_input_without_optional_datasets() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let mut input = sample_input();
        input.p_source_input = None;
        input.sensor_mask_index = None;

        write_kwave_input(&path, &input).expect("write input");
        let loaded = read_kwave_input(&path).expect("read input");

        assert_eq!(loaded, input);
    }

    #[test]
    fn round_trip_output_both_and_single_and_empty() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let p_final = Array3::from_shape_fn((2, 3, 4), |[i, j, k]| {
            -10.0 + i as f64 + 3.0 * j as f64 - 5.0 * k as f64
        });
        let p_max = Array3::from_shape_fn((2, 3, 4), |[i, j, k]| {
            100.0 + i as f64 + 2.0 * j as f64 + 4.0 * k as f64
        });

        let both = KWaveCppOutput {
            p_final: Some(p_final.clone()),
            p_max: Some(p_max),
        };
        write_kwave_output(&path, &both).expect("write both");
        let hdf5_out = open_hdf5(&path).expect("open output raw");
        let out_root_addr = hdf5_out.open_path("/").expect("output root path");
        let out_attrs = hdf5_out
            .attributes_at(out_root_addr)
            .expect("output root attributes");
        let file_type_attr = out_attrs
            .iter()
            .find(|a| a.name == ATTR_FILE_TYPE)
            .expect("missing file_type");
        assert_eq!(
            std::str::from_utf8(&file_type_attr.raw_data)
                .expect("utf8")
                .trim_end_matches('\0'),
            KWAVE_FILE_TYPE_OUTPUT
        );
        let p_final_attrs = hdf5_out
            .attributes_at(hdf5_out.open_path("/p_final").expect("p_final path"))
            .expect("p_final attrs");
        assert!(
            p_final_attrs
                .iter()
                .any(|a| a.name == ATTR_DOMAIN_TYPE
                    && a.raw_data == KWAVE_DOMAIN_TYPE_REAL.as_bytes())
        );
        assert!(p_final_attrs
            .iter()
            .any(|a| a.name == ATTR_DATA_TYPE && a.raw_data == KWAVE_DATA_TYPE_FLOAT.as_bytes()));
        assert_eq!(read_kwave_output(&path).expect("read both"), both);

        let only_final = KWaveCppOutput {
            p_final: Some(p_final),
            p_max: None,
        };
        write_kwave_output(&path, &only_final).expect("write only_final");
        assert_eq!(
            read_kwave_output(&path).expect("read only_final"),
            only_final
        );

        let empty = KWaveCppOutput::default();
        write_kwave_output(&path, &empty).expect("write empty");
        assert_eq!(read_kwave_output(&path).expect("read empty"), empty);
    }

    #[test]
    fn reader_accepts_chunked_3d_dataset_and_singleton_2d_mask_and_1d_source() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
        let f64_dt = f64_datatype();
        let u64_dt = u64_datatype();
        let contig = DatasetCreationProps::default();
        let chunked = DatasetCreationProps {
            layout: DatasetLayout::Chunked,
            chunk_dims: Some(vec![1, 2, 2]),
            ..DatasetCreationProps::default()
        };

        let dims = [2, 2, 2];
        let c0_raw: Vec<u8> = (0..8)
            .flat_map(|i| (1500.0 + i as f64).to_le_bytes())
            .collect();
        let rho0_raw: Vec<u8> = (0..8)
            .flat_map(|i| (1000.0 + i as f64).to_le_bytes())
            .collect();
        let shape3 = Shape::fixed(&dims);

        builder
            .add_dataset(DATASET_C0, &f64_dt, &shape3, &c0_raw, &chunked)
            .expect("c0");
        builder
            .add_dataset(DATASET_RHO0, &f64_dt, &shape3, &rho0_raw, &contig)
            .expect("rho0");
        for (name, val) in [
            (DATASET_DX, 1.0e-3_f64),
            (DATASET_DY, 1.0e-3_f64),
            (DATASET_DZ, 1.0e-3_f64),
            (DATASET_DT, 1.0e-7_f64),
        ] {
            builder
                .add_dataset(
                    name,
                    &f64_dt,
                    &Shape::fixed(&[1]),
                    &val.to_le_bytes(),
                    &contig,
                )
                .expect(name);
        }
        builder
            .add_dataset(
                DATASET_NT,
                &u64_dt,
                &Shape::fixed(&[1]),
                &3_u64.to_le_bytes(),
                &contig,
            )
            .expect("Nt");
        let p_src_raw: Vec<u8> = [1.0_f64, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        builder
            .add_dataset(
                DATASET_P_SOURCE_INPUT,
                &f64_dt,
                &Shape::fixed(&[3]),
                &p_src_raw,
                &contig,
            )
            .expect("p_source_input");
        let mask_raw: Vec<u8> = [1_u64, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        builder
            .add_dataset(
                DATASET_SENSOR_MASK_INDEX,
                &u64_dt,
                &Shape::fixed(&[2, 1]),
                &mask_raw,
                &contig,
            )
            .expect("sensor_mask_index");

        write_builder(&path, builder).expect("write");
        let loaded = read_kwave_input(&path).expect("read");
        assert_eq!(loaded.c0[[1, 0, 1]], 1505.0);
        assert_eq!(loaded.nt, 3);
        assert_eq!(loaded.p_source_input.expect("source").shape(), [1, 3]);
        assert_eq!(loaded.sensor_mask_index.expect("mask"), vec![1, 8]);
    }

    #[test]
    fn write_validation_rejects_invalid_inputs_and_outputs() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();

        let mut bad = sample_input();
        bad.rho0 = Array3::from_elem((2, 2, 4), 1000.0);
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.c0[[0, 0, 0]] = 0.0;
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.dt = f64::NAN;
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.nt = 0;
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.sensor_mask_index = Some(vec![0]);
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.sensor_mask_index = Some(vec![25]);
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.p_source_input = Some(Array2::from_elem((1, 2), f64::INFINITY));
        assert!(write_kwave_input(&path, &bad).is_err());

        let mut bad = sample_input();
        bad.p_source_input = Some(Array2::from_elem((1, 6), 1.0));
        assert!(write_kwave_input(&path, &bad).is_err());

        let bad_out = KWaveCppOutput {
            p_final: Some(Array3::zeros((2, 2, 2))),
            p_max: Some(Array3::zeros((2, 2, 3))),
        };
        assert!(write_kwave_output(&path, &bad_out).is_err());
    }

    #[test]
    fn read_rejects_negative_signed_nt_and_accepts_non_negative_signed_nt() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let i64_dt = Datatype::Integer {
            bits: NonZeroUsize::new(64).expect("64 is non-zero"),
            byte_order: ByteOrder::LittleEndian,
            signed: true,
        };
        let f64_dt = f64_datatype();
        let contig = DatasetCreationProps::default();
        let shape3 = Shape::fixed(&[1, 1, 1]);
        let scalar = Shape::scalar();

        let build_with_nt = |nt_val: i64| {
            let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
            builder
                .add_dataset(
                    DATASET_C0,
                    &f64_dt,
                    &shape3,
                    &1500.0_f64.to_le_bytes(),
                    &contig,
                )
                .expect("c0");
            builder
                .add_dataset(
                    DATASET_RHO0,
                    &f64_dt,
                    &shape3,
                    &1000.0_f64.to_le_bytes(),
                    &contig,
                )
                .expect("rho0");
            for (name, val) in [
                (DATASET_DX, 1.0e-3_f64),
                (DATASET_DY, 1.0e-3_f64),
                (DATASET_DZ, 1.0e-3_f64),
                (DATASET_DT, 1.0e-7_f64),
            ] {
                builder
                    .add_dataset(name, &f64_dt, &scalar, &val.to_le_bytes(), &contig)
                    .expect(name);
            }
            builder
                .add_dataset(DATASET_NT, &i64_dt, &scalar, &nt_val.to_le_bytes(), &contig)
                .expect("Nt");
            builder
        };

        write_builder(&path, build_with_nt(-5)).expect("write negative Nt");
        let err = read_kwave_input(&path).expect_err("negative signed Nt must be rejected");
        assert!(
            err.to_string().contains("non-negative"),
            "unexpected error for negative Nt: {err}"
        );

        write_builder(&path, build_with_nt(7)).expect("write positive signed Nt");
        let loaded = read_kwave_input(&path).expect("positive signed Nt should succeed");
        assert_eq!(loaded.nt, 7);
    }

    #[test]
    fn reader_accepts_kwave_3d_promoted_scalars_source_and_mask() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
        let f64_dt = f64_datatype();
        let u64_dt = u64_datatype();
        let contig = DatasetCreationProps::default();

        // Logical shape [nx=2, ny=3, nz=4] stored in HDF5 C-order [4, 3, 2].
        let c0_raw: Vec<u8> = (0..24)
            .flat_map(|idx| (1500.0 + idx as f64).to_le_bytes())
            .collect();
        let rho0_raw: Vec<u8> = (0..24)
            .flat_map(|idx| (1000.0 + idx as f64).to_le_bytes())
            .collect();
        builder
            .add_dataset(
                DATASET_C0,
                &f64_dt,
                &Shape::fixed(&[4, 3, 2]),
                &c0_raw,
                &contig,
            )
            .expect("c0");
        builder
            .add_dataset(
                DATASET_RHO0,
                &f64_dt,
                &Shape::fixed(&[4, 3, 2]),
                &rho0_raw,
                &contig,
            )
            .expect("rho0");
        for (name, val) in [
            (DATASET_DX, 1.0e-3_f64),
            (DATASET_DY, 1.0e-3_f64),
            (DATASET_DZ, 1.0e-3_f64),
            (DATASET_DT, 1.0e-7_f64),
        ] {
            builder
                .add_dataset(
                    name,
                    &f64_dt,
                    &Shape::fixed(&[1, 1, 1]),
                    &val.to_le_bytes(),
                    &contig,
                )
                .expect(name);
        }
        builder
            .add_dataset(
                DATASET_NT,
                &u64_dt,
                &Shape::fixed(&[1, 1, 1]),
                &5_u64.to_le_bytes(),
                &contig,
            )
            .expect("Nt");
        // Logical [n_src=2, nt=5] stored as k-Wave write_matrix shape [1, 5, 2].
        let p_src_raw: Vec<u8> = (0..10)
            .flat_map(|idx| (idx as f64 + 1.0).to_le_bytes())
            .collect();
        builder
            .add_dataset(
                DATASET_P_SOURCE_INPUT,
                &f64_dt,
                &Shape::fixed(&[1, 5, 2]),
                &p_src_raw,
                &contig,
            )
            .expect("p_source_input");
        let mask_raw: Vec<u8> = [1_u64, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
        builder
            .add_dataset(
                DATASET_SENSOR_MASK_INDEX,
                &u64_dt,
                &Shape::fixed(&[1, 1, 2]),
                &mask_raw,
                &contig,
            )
            .expect("sensor_mask_index");

        write_builder(&path, builder).expect("write");
        let loaded = read_kwave_input(&path).expect("read");
        assert_eq!(loaded.c0.shape(), [2, 3, 4]);
        // Offset i + nx*(j + ny*k) = 1 + 2*(2 + 3*3) = 23.
        assert_eq!(loaded.c0[[1, 2, 3]], 1523.0);
        assert_eq!(loaded.c0[[1, 0, 0]], 1501.0);
        assert_eq!(loaded.c0[[0, 1, 0]], 1502.0);
        assert_eq!(loaded.c0[[0, 0, 1]], 1506.0);
        let p_src = loaded.p_source_input.expect("source");
        assert_eq!(p_src.shape(), [2, 5]);
        assert_eq!(p_src[[1, 0]], 2.0);
        assert_eq!(p_src[[0, 1]], 3.0);
        assert_eq!(loaded.sensor_mask_index.expect("mask"), vec![1, 24]);
    }

    #[test]
    fn read_rejects_missing_required_dataset_and_corrupt_file() {
        let path = tempfile::NamedTempFile::new()
            .expect("temp")
            .into_temp_path();
        let builder = Hdf5FileBuilder::new(FileCreationProps::default());
        write_builder(&path, builder).expect("write empty");
        assert!(read_kwave_input(&path).is_err());

        std::fs::write(&path, b"not an hdf5 file").expect("corrupt write");
        assert!(read_kwave_input(&path).is_err());
        assert!(read_kwave_output(&path).is_err());
    }
}
