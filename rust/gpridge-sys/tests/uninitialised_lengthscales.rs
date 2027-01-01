use gpridge_sys as gpr;
use gpridge_sys::safe;

pub(crate) fn uninitialised_model_lengthscales_are_invalid() {
    // gpr_model_n_lengthscales is 0 before model_init, and
    // gpr_model_get_lengthscales returns GPR_ERR_INVALID_ARG for that model.
    let model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    assert_eq!(model.n_lengthscales(), 0);
    let err = model
        .lengthscales()
        .expect_err("an uninitialised model must propagate gpr_model_get_lengthscales");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    assert_eq!(err.status_name, "GPR_ERR_INVALID_ARG");
    assert!(
        err.message.contains("gpr_model_get_lengthscales"),
        "{}",
        err.message
    );
    assert_eq!(err.message, safe::last_error_message());
    assert_eq!(err.status_name, safe::status_name(err.status));

    let atoms = safe::Atoms::simple(2).expect("atoms");
    let mut ready = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    let cfg = safe::model_config_defaults();
    ready.init(&cfg, &atoms).expect("init");
    let scales = ready
        .lengthscales()
        .expect("an initialised model returns its length scales");
    assert_eq!(scales.len(), ready.n_lengthscales() as usize);
    assert!(scales.iter().all(|value| value.is_finite()));
}
