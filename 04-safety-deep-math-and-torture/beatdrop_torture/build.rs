fn main() {
    println!("cargo:rustc-link-search=native=/Users/user/gravity/audio_investigation/safety_deep");
    println!("cargo:rustc-link-lib=static=torture_ffi");
}
