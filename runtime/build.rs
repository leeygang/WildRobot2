fn main() {
    println!("cargo:rerun-if-changed=vendor/fusion");
    println!("cargo:rerun-if-changed=src/fusion.c");
    cc::Build::new()
        .include("vendor/fusion")
        .define("FUSION_USE_NORMAL_SQRT", None)
        .files([
            "vendor/fusion/FusionAhrs.c",
            "vendor/fusion/FusionOffset.c",
            "vendor/fusion/FusionCompass.c",
            "src/fusion.c",
        ])
        .compile("fusion");
}
