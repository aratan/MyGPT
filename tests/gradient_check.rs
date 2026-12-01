use mini_gpt::loss::cross_entropy;
use mini_gpt::GPT;

fn loss(model: &GPT, inputs: &[u32], targets: &[u32], mask: &[u8]) -> f32 {
    let logits = model.forward(inputs, 1, inputs.len()).unwrap();
    cross_entropy(&logits, targets, mask).unwrap()
}

#[test]
fn analytical_gradients_match_central_finite_differences_across_all_parameter_groups() {
    // Modelo pequeño pero con atención, LayerNorm, MLP, embeddings y proyección
    // de salida. Se comprueban parámetros de todos los tensores, no solo el head.
    let mut model = GPT::new(24, 8, 2, 1, 16, 8, 13, 1.0e-5).unwrap();
    let inputs = [1u32, 2, 3, 4];
    let targets = [2u32, 3, 4, 5];
    let mask = [1u8; 4];

    model.zero_grad();
    let baseline_loss = model
        .backward(&inputs, 1, inputs.len(), &targets, &mask)
        .unwrap();
    assert!(baseline_loss.is_finite());

    let epsilon = 2.0e-3f32;
    let absolute_tolerance = 3.0e-3f32;
    let relative_tolerance = 5.0e-2f32;
    let mut checked = 0usize;

    for parameter_index in 0..model.parameter_count_refs() {
        let (parameter, gradient) = model.parameter(parameter_index).unwrap();
        let parameter_len = parameter.size();
        assert_eq!(parameter_len, gradient.size());
        let mut coordinates = vec![0, parameter_len / 2, parameter_len - 1];
        coordinates.sort_unstable();
        coordinates.dedup();

        for coordinate in coordinates {
            let original = model.parameter(parameter_index).unwrap().0.data()[coordinate];
            let analytical = model.parameter(parameter_index).unwrap().1.data()[coordinate];

            model.parameter_mut(parameter_index).unwrap().0.data_mut()[coordinate] =
                original + epsilon;
            let loss_plus = loss(&model, &inputs, &targets, &mask);

            model.parameter_mut(parameter_index).unwrap().0.data_mut()[coordinate] =
                original - epsilon;
            let loss_minus = loss(&model, &inputs, &targets, &mask);

            model.parameter_mut(parameter_index).unwrap().0.data_mut()[coordinate] = original;

            let numerical = (loss_plus - loss_minus) / (2.0 * epsilon);
            let error = (analytical - numerical).abs();
            let tolerance = absolute_tolerance
                + relative_tolerance * analytical.abs().max(numerical.abs());

            assert!(
                analytical.is_finite()
                    && numerical.is_finite()
                    && error <= tolerance,
                "gradiente incorrecto: tensor={parameter_index}, índice={coordinate},                  analítico={analytical:.7e}, numérico={numerical:.7e},                  error={error:.7e}, tolerancia={tolerance:.7e}"
            );
            checked += 1;
        }
    }

    assert!(checked >= model.parameter_count_refs());
}
