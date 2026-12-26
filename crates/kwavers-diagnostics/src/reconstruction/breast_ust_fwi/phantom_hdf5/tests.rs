use super::*;
use consus_core::Layout;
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
