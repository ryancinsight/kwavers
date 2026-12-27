use super::*;
use crate::reconstruction::breast_ust_fwi::{
    load_ali_2025_breast_phantom_with_config, BreastUstAliPhantomFileFormat,
    BreastUstAliPhantomLoadConfig,
};
use consus_core::{Datatype, Layout, NumericElement, Shape};
use consus_hdf5::constants::UNDEFINED_ADDRESS;
use consus_hdf5::file::writer::{
    ArraySpec, AttributeSpec, DatasetCreationProps, FileCreationProps, Hdf5FileBuilder,
};
use leto::Array3;

/// MATLAB stores a 2 x 3 x 4 volume as a 4 x 3 x 2 dataset.
#[test]
fn loader_reads_fortran_order_dataset_with_spacing_attribute() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    let dims = [2, 3, 4];
    let speed = |[i, j, k]: [usize; 3]| 1450.0 + i as f64 + 10.0 * j as f64 + 100.0 * k as f64;
    let values: Vec<f64> = (0..dims[2])
        .flat_map(|k| (0..dims[1]).flat_map(move |j| (0..dims[0]).map(move |i| speed([i, j, k]))))
        .collect();
    write_dataset(
        &path,
        "/phantom/sound_speed_m_s",
        Layout::ColumnMajor,
        &values,
        dims,
        Some(8.0e-4),
        DatasetCreationProps::default(),
    );

    let phantom = load_ali_2025_breast_phantom_from_hdf5(&path).expect("phantom");

    assert_eq!(phantom.model_family, BREAST_UST_ALI_2025_PHANTOM_MODEL);
    assert_eq!(phantom.dataset_path, "/phantom/sound_speed_m_s");
    assert_eq!(phantom.dimensions(), (2, 3, 4));
    assert_eq!(phantom.spacing_m, 8.0e-4);
    assert_eq!(
        phantom.sound_speed_m_s,
        Array3::from_shape_fn((2, 3, 4), speed)
    );
    assert_eq!(
        phantom.physical_extent_m(),
        [2.0 * 8.0e-4, 3.0 * 8.0e-4, 4.0 * 8.0e-4]
    );
}

#[test]
fn loader_reads_chunked_dataset_and_converts_kilometers_per_second() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    let dims = [2, 2, 2];
    let values: Vec<f64> = vec![1.45, 1.46, 1.47, 1.48, 1.49, 1.50, 1.51, 1.52];
    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![1, 2, 2]),
        ..DatasetCreationProps::default()
    };
    write_dataset(&path, "/sos", Layout::RowMajor, &values, dims, None, dcpl);

    let phantom = load_ali_2025_breast_phantom_from_hdf5_with_config(
        &path,
        BreastUstAliPhantomHdf5Config {
            sound_speed_dataset_path: Some("/sos".to_owned()),
            spacing_m: Some(1.6e-3),
            sound_speed_unit: BreastUstSoundSpeedUnit::KilometersPerSecond,
            storage_order: BreastUstPhantomStorageOrder::CContiguous,
        },
    )
    .expect("phantom");

    assert_eq!(phantom.sound_speed_m_s[[0, 0, 0]], 1450.0);
    assert_eq!(phantom.sound_speed_m_s[[1, 1, 1]], 1520.0);
    assert_eq!(phantom.storage_order.label(), "c_contiguous");
    assert_eq!(phantom.spacing_m, 1.6e-3);
}

#[test]
fn loader_rejects_missing_spacing_when_config_omits_spacing() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    let dims = [1, 2, 2];
    let values: Vec<f64> = vec![1450.0, 1460.0, 1470.0, 1480.0];
    write_dataset(
        &path,
        "/sos",
        Layout::RowMajor,
        &values,
        dims,
        None,
        DatasetCreationProps::default(),
    );

    let err = load_ali_2025_breast_phantom_from_hdf5(&path).expect_err("missing spacing must fail");

    assert!(err.to_string().contains("spacing_m missing"));
}

/// A damaged file must not look like one without a sound-speed dataset.
#[test]
fn loader_reports_a_damaged_group() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    write_dataset(
        &path,
        "/phantom/sos",
        Layout::RowMajor,
        &[1500.0],
        [1, 1, 1],
        Some(1.0e-3),
        DatasetCreationProps::default(),
    );
    let mut image = std::fs::read(&path).expect("read");
    // The first object header is that of the dataset, and the second the group's.
    let group = image
        .windows(4)
        .enumerate()
        .filter(|(_, signature)| signature == b"OHDR")
        .nth(1)
        .expect("group header")
        .0;
    image[group] = b'X';
    std::fs::write(&path, image).expect("write");

    let err = load_ali_2025_breast_phantom_from_hdf5(&path).expect_err("damaged");

    assert!(
        err.to_string()
            .contains("cannot look up HDF5 path '/phantom/"),
        "{err}"
    );
}

/// MATLAB puts 512 bytes before the HDF5 file, and stores a 2 x 3 x 4 array as a
/// 4 x 3 x 2 dataset. `tests/data/generate_matlab_v73_phantom.py` has the values.
#[test]
fn a_file_with_the_header_of_matlab_v73_is_detected_and_read() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/matlab_v73_phantom.mat");
    let config = BreastUstAliPhantomLoadConfig {
        hdf5: BreastUstAliPhantomHdf5Config {
            sound_speed_unit: BreastUstSoundSpeedUnit::KilometersPerSecond,
            ..BreastUstAliPhantomHdf5Config::default()
        },
        ..BreastUstAliPhantomLoadConfig::default()
    };
    assert_eq!(config.format, BreastUstAliPhantomFileFormat::Auto);

    let phantom = load_ali_2025_breast_phantom_with_config(&path, config).expect("phantom");

    assert_eq!(phantom.dataset_path, "/sos");
    assert_eq!(phantom.dimensions(), (2, 3, 4));
    assert_eq!(phantom.spacing_m, 0.8 * 1.0e-3);
    for ([i, j, k], &found) in phantom.sound_speed_m_s.indexed_iter() {
        // The chunk with the last two planes was never written.
        let expected = if k < 2 {
            1450.0 + (i + 10 * j + 100 * k) as f64
        } else {
            1500.0
        };
        assert!(
            (found - expected).abs() < 1.0e-9,
            "[{i}, {j}, {k}]: {found} is not {expected}"
        );
    }
}

#[test]
fn a_file_of_another_format_is_not_detected() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    for content in [&b""[..], b"speed of sound", &[0; 4096]] {
        std::fs::write(&path, content).expect("write");
        let error = load_ali_2025_breast_phantom_with_config(
            &path,
            BreastUstAliPhantomLoadConfig::default(),
        )
        .expect_err("no container");
        assert!(
            error
                .to_string()
                .contains("unsupported Ali 2025 phantom container"),
            "{error}"
        );
    }
}

/// Datasets without storage, which state a volume of any size in a small file. The
/// first is over the 64 MiB that Consus allows by default, and is read: it has zeros,
/// which are not a speed. The others would take more than 2 GiB as `f64`.
#[test]
fn the_size_of_a_volume_is_limited_by_its_values() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    let load = |datatype: &Datatype, extent: usize| {
        let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
        builder
            .add_virtual_dataset(
                "sos",
                datatype,
                &Shape::fixed(&[extent; 3]),
                UNDEFINED_ADDRESS,
                &DatasetCreationProps::default(),
            )
            .expect("dataset");
        std::fs::write(&path, builder.finish().expect("hdf5 bytes")).expect("write");
        let config = BreastUstAliPhantomHdf5Config {
            spacing_m: Some(1.0e-3),
            ..BreastUstAliPhantomHdf5Config::default()
        };
        load_ali_2025_breast_phantom_from_hdf5_with_config(&path, config)
            .expect_err("no volume")
            .to_string()
    };

    let error = load(&f64::DATATYPE, 204);
    assert!(
        error.contains("sound speed must be positive"),
        "204^3: {error}"
    );
    for datatype in [&f64::DATATYPE, &u8::DATATYPE] {
        let error = load(datatype, 646);
        assert!(error.contains("budget exceeded"), "646^3: {error}");
    }
}

/// A group with the name of a dataset that the search tries first.
#[test]
fn a_group_is_not_taken_for_the_dataset() {
    let path = tempfile::NamedTempFile::new()
        .expect("temp")
        .into_temp_path();
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .begin_group("sos")
        .finish_with_attributes(&[])
        .expect("group");
    let attributes = [AttributeSpec::number("spacing_m", 1.0e-3)];
    let volume = ArraySpec {
        attributes: &attributes,
        ..ArraySpec::new("SOS", &[1, 1, 1], &[1500.0_f64])
    };
    builder.add_array(&volume).expect("dataset");
    std::fs::write(&path, builder.finish().expect("hdf5 bytes")).expect("write");

    let phantom = load_ali_2025_breast_phantom_from_hdf5(&path).expect("phantom");

    assert_eq!(phantom.dataset_path, "/SOS");
}

fn write_dataset(
    path: &Path,
    dataset_path: &str,
    layout: Layout,
    values: &[f64],
    dims: [usize; 3],
    spacing_m: Option<f64>,
    dcpl: DatasetCreationProps,
) {
    let attributes: Vec<_> = spacing_m
        .map(|spacing| AttributeSpec::number("spacing_m", spacing))
        .into_iter()
        .collect();
    let (group, name) = dataset_path.trim_start_matches('/').split_once('/').map_or(
        (None, dataset_path.trim_start_matches('/')),
        |(group, name)| (Some(group), name),
    );
    let array = ArraySpec {
        layout,
        dcpl,
        attributes: &attributes,
        ..ArraySpec::new(name, &dims, values)
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    if let Some(group) = group {
        let mut group = builder.begin_group(group);
        group.add_array(&array).expect("dataset");
        group.finish_with_attributes(&[]).expect("group");
    } else {
        builder.add_array(&array).expect("dataset");
    }
    std::fs::write(path, builder.finish().expect("hdf5 bytes")).expect("write");
}
