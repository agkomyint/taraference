//! Debug probe: feed token ids (comma separated) one at a time, print top-5 logits per step.
//! cargo run --release -p taraference-core --example logit_probe -- MODEL.gguf 1,2,3 [batch]
use taraference_core::{CudaModel, DecodeBackend};
use taraference_gguf::GgufFile;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let gguf = GgufFile::open(&a[1])?;
    if let Some(t) = a[2].strip_prefix("text:") {
        let tk = taraference_core::Tokenizer::from_gguf(&gguf)?;
        let ids = tk.encode(t, false);
        println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
        return Ok(());
    }
    let ids: Vec<u32> = a[2].split(',').map(|s| s.trim().parse().unwrap()).collect();
    let batch = a.get(3).is_some();
    let mut m = CudaModel::load_with(&gguf, DecodeBackend::default())?;
    m.set_cuda_graph(false);
    let mut kv = m.alloc_kv(1024)?;
    let top = |m: &CudaModel| -> anyhow::Result<String> {
        let mut l = m.current_logits()?;
        l.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
        Ok(l.iter().take(5).map(|(i, v)| format!("{i}:{v:.3}")).collect::<Vec<_>>().join(" "))
    };
    if batch {
        m.forward_greedy(&ids, &mut kv)?;
        println!("batch last: {}", top(&m)?);
    } else {
        for (p, &t) in ids.iter().enumerate() {
            m.forward_greedy(&[t], &mut kv)?;
            println!("pos {p} tok {t}: {}", top(&m)?);
        }
    }
    Ok(())
}
