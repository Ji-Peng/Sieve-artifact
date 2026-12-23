use libcrux_ml_dsa::{ml_dsa_44, ml_dsa_65, ml_dsa_87, MLDSASignature, MLDSAVerificationKey};
use std::env;
use std::fs;
use std::process;

fn verify_one(param: u32, pk: &[u8], sig: &[u8], msg: &[u8]) -> Result<(), String> {
    match param {
        44 => {
            let pk_arr: [u8; 1312] = pk
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-44 pk length {}", pk.len()))?;
            let sig_arr: [u8; 2420] = sig
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-44 sig length {}", sig.len()))?;
            let vk = MLDSAVerificationKey::new(pk_arr);
            let sg = MLDSASignature::new(sig_arr);
            ml_dsa_44::verify(&vk, msg, b"", &sg)
                .map_err(|e| format!("libcrux ML-DSA-44 verify failed: {:?}", e))
        }
        65 => {
            let pk_arr: [u8; 1952] = pk
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-65 pk length {}", pk.len()))?;
            let sig_arr: [u8; 3309] = sig
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-65 sig length {}", sig.len()))?;
            let vk = MLDSAVerificationKey::new(pk_arr);
            let sg = MLDSASignature::new(sig_arr);
            ml_dsa_65::verify(&vk, msg, b"", &sg)
                .map_err(|e| format!("libcrux ML-DSA-65 verify failed: {:?}", e))
        }
        87 => {
            let pk_arr: [u8; 2592] = pk
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-87 pk length {}", pk.len()))?;
            let sig_arr: [u8; 4627] = sig
                .try_into()
                .map_err(|_| format!("invalid ML-DSA-87 sig length {}", sig.len()))?;
            let vk = MLDSAVerificationKey::new(pk_arr);
            let sg = MLDSASignature::new(sig_arr);
            ml_dsa_87::verify(&vk, msg, b"", &sg)
                .map_err(|e| format!("libcrux ML-DSA-87 verify failed: {:?}", e))
        }
        _ => Err(format!("unsupported parameter set {}", param)),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("Usage: {} <44|65|87> <pk.bin> <sig.bin> <msg.bin>", args[0]);
        process::exit(2);
    }
    let param: u32 = args[1].parse().unwrap_or(0);
    let pk = fs::read(&args[2]).unwrap_or_else(|e| {
        eprintln!("read pk failed: {}", e);
        process::exit(2);
    });
    let sig = fs::read(&args[3]).unwrap_or_else(|e| {
        eprintln!("read sig failed: {}", e);
        process::exit(2);
    });
    let msg = fs::read(&args[4]).unwrap_or_else(|e| {
        eprintln!("read msg failed: {}", e);
        process::exit(2);
    });

    if let Err(err) = verify_one(param, &pk, &sig, &msg) {
        eprintln!("{}", err);
        process::exit(1);
    }

    // Confirm tampered signature and tampered message are rejected.
    let mut bad_sig = sig.clone();
    bad_sig[0] ^= 0x01;
    if verify_one(param, &pk, &bad_sig, &msg).is_ok() {
        eprintln!("libcrux accepted corrupted signature");
        process::exit(1);
    }
    let mut bad_msg = msg.clone();
    bad_msg.push(0xAA);
    if verify_one(param, &pk, &sig, &bad_msg).is_ok() {
        eprintln!("libcrux accepted corrupted message");
        process::exit(1);
    }
}
