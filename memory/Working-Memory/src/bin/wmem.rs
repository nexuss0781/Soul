//! Command-line operations for durable working memory checkpoints.
use working_memory::{
    unix_now, Atom, BindingId, Error, ItemId, Manipulation, Memory, Modality, Payload, Result,
    Store, Task,
};

const HELP: &str = "wmem 1.0.0 — durable working memory
Usage (NOW is nanoseconds or 'now'; P/V are pl/visual; '-' omits a reference):
  wmem create FILE
  wmem verify FILE
  wmem inspect FILE NOW
  wmem speak FILE NOW ARTICULATION_NS SOURCE_U128 ATOM [ATOM ...]  (1..4)
  wmem observe FILE NOW SOURCE_U128 ATOM [ATOM ...]
  wmem rehearse FILE NOW ITEM_ID
  wmem update FILE NOW P/V ITEM_ID ATOM [ATOM ...]
  wmem reverse FILE NOW P/V ITEM_ID
  wmem rotate FILE NOW P/V ITEM_ID AMOUNT
  wmem swap FILE NOW P/V ITEM_ID INDEX INDEX
  wmem remove FILE NOW P/V ITEM_ID
  wmem bind FILE NOW PL_ID/- VISUAL_ID/- LTM_U128/-
  wmem unbind FILE NOW BINDING_ID
  wmem switch FILE NOW TASK_ID P/V
  wmem coordinate FILE NOW TASK_ID P/V TASK_ID P/V
  wmem inhibit FILE NOW pl/visual/eb on/off
  wmem clear FILE NOW
All mutations are explicit durable transactions. inspect emits hex payload bytes.
Exit codes: 0 success, 1 usage/model/I/O error, 2 corrupt, 3 busy, 4 poisoned.";

fn number<T: std::str::FromStr>(s: &str) -> Result<T> {
    s.parse()
        .map_err(|_| Error::Invalid("expected unsigned decimal integer"))
}
fn modality(s: &str) -> Result<Modality> {
    match s {
        "pl" => Ok(Modality::Phonological),
        "visual" => Ok(Modality::Visual),
        _ => Err(Error::Invalid("expected pl or visual")),
    }
}
fn payload(args: &[String]) -> Result<Payload> {
    if args.is_empty() || args.len() > 4 {
        return Err(Error::Invalid("requires 1..4 atoms"));
    }
    let atoms = args
        .iter()
        .map(|s| Atom::new(s.as_bytes()))
        .collect::<Result<Vec<_>>>()?;
    Payload::new(&atoms)
}
fn optional<T: std::str::FromStr>(s: &str) -> Result<Option<T>> {
    if s == "-" {
        Ok(None)
    } else {
        Ok(Some(number(s)?))
    }
}
fn task(id: &str, m: &str) -> Result<Task> {
    Ok(Task {
        id: number(id)?,
        modality: modality(m)?,
    })
}
fn inspect(m: &Memory, now: u64) -> Result<()> {
    if now < m.last_mutation_ns() {
        return Err(Error::ClockRegression);
    }
    println!(
        "time={} chunks={}/12 executive={:?}",
        m.last_mutation_ns(),
        m.len(),
        m.executive()
    );
    for (name, modality) in [("pl", Modality::Phonological), ("visual", Modality::Visual)] {
        for i in m.items(modality) {
            print!(
                "{name} id={} source={} created={} refreshed={} articulation_ns={}",
                i.id().0,
                i.source(),
                i.created_at(),
                i.refreshed_at(),
                i.articulation_ns()
            );
            if modality == Modality::Phonological {
                print!(" retention={:.9}", m.retention(i.id(), now)?);
            }
            for atom in i.payload().atoms() {
                print!(" atom=");
                for byte in atom.bytes() {
                    print!("{byte:02x}");
                }
            }
            println!();
        }
    }
    for b in m.bindings() {
        println!(
            "eb id={} pl={:?} visual={:?} ltm={:?}",
            b.id().0,
            b.phonological().map(|x| x.0),
            b.visual().map(|x| x.0),
            b.ltm()
        );
    }
    println!("stats={:?}", m.stats());
    Ok(())
}
fn mutate(command: &str, m: &mut Memory, a: &[String], now: u64) -> Result<String> {
    match command {
        "speak" if (3..=6).contains(&a.len()) => {
            let result = m.speak(payload(&a[2..])?, number(&a[0])?, number(&a[1])?, now)?;
            Ok(format!("id={} evicted={:?}", result.id.0, result.evicted))
        }
        "observe" if (2..=5).contains(&a.len()) => {
            let result = m.observe(payload(&a[1..])?, number(&a[0])?, now)?;
            Ok(format!("id={} evicted={:?}", result.id.0, result.evicted))
        }
        "rehearse" if a.len() == 1 => {
            m.rehearse(ItemId(number(&a[0])?), now)?;
            Ok("rehearsed".into())
        }
        "update" if (3..=6).contains(&a.len()) => {
            m.update(
                modality(&a[0])?,
                ItemId(number(&a[1])?),
                payload(&a[2..])?,
                now,
            )?;
            Ok("updated".into())
        }
        "reverse" if a.len() == 2 => {
            m.manipulate(
                modality(&a[0])?,
                ItemId(number(&a[1])?),
                Manipulation::Reverse,
                now,
            )?;
            Ok("manipulated".into())
        }
        "rotate" if a.len() == 3 => {
            m.manipulate(
                modality(&a[0])?,
                ItemId(number(&a[1])?),
                Manipulation::RotateLeft(number(&a[2])?),
                now,
            )?;
            Ok("manipulated".into())
        }
        "swap" if a.len() == 4 => {
            m.manipulate(
                modality(&a[0])?,
                ItemId(number(&a[1])?),
                Manipulation::Swap(number(&a[2])?, number(&a[3])?),
                now,
            )?;
            Ok("manipulated".into())
        }
        "remove" if a.len() == 2 => {
            m.remove(modality(&a[0])?, ItemId(number(&a[1])?), now)?;
            Ok("removed".into())
        }
        "bind" if a.len() == 3 => {
            let id = m.bind(
                optional::<u64>(&a[0])?.map(ItemId),
                optional::<u64>(&a[1])?.map(ItemId),
                optional(&a[2])?,
                now,
            )?;
            Ok(format!("binding={}", id.0))
        }
        "unbind" if a.len() == 1 => {
            m.unbind(BindingId(number(&a[0])?), now)?;
            Ok("unbound".into())
        }
        "switch" if a.len() == 2 => {
            m.switch(task(&a[0], &a[1])?, now)?;
            Ok("switched".into())
        }
        "coordinate" if a.len() == 4 => {
            m.coordinate(task(&a[0], &a[1])?, task(&a[2], &a[3])?, now)?;
            Ok("coordinated".into())
        }
        "inhibit" if a.len() == 2 => {
            let blocked = match a[1].as_str() {
                "on" => true,
                "off" => false,
                _ => return Err(Error::Invalid("expected on/off")),
            };
            if a[0] == "eb" {
                m.inhibit_binding(blocked, now)?;
            } else {
                m.inhibit(modality(&a[0])?, blocked, now)?;
            }
            Ok("inhibition updated".into())
        }
        "clear" if a.is_empty() => {
            m.clear(now)?;
            Ok("cleared".into())
        }
        _ => Err(Error::Invalid(
            "unknown command or wrong argument count; use --help",
        )),
    }
}
fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("{HELP}");
        return Ok(());
    }
    if args.len() < 2 {
        return Err(Error::Invalid("missing command/path; use --help"));
    }
    let command = args[0].as_str();
    if command == "create" && args.len() == 2 {
        let s = Store::create(&args[1])?;
        println!("created generation={}", s.recovery().generation);
        return Ok(());
    }
    let mut s = Store::open(&args[1])?;
    if command == "verify" && args.len() == 2 {
        println!(
            "valid generation={} active_bank={} degraded={}",
            s.recovery().generation,
            s.recovery().active_bank,
            s.recovery().degraded
        );
        return Ok(());
    }
    if args.len() < 3 {
        return Err(Error::Invalid("missing time"));
    }
    let now = if args[2] == "now" {
        unix_now()?
    } else {
        number(&args[2])?
    };
    if command == "inspect" {
        if args.len() != 3 {
            return Err(Error::Invalid("unexpected inspect argument"));
        }
        println!(
            "generation={} degraded={}",
            s.recovery().generation,
            s.recovery().degraded
        );
        return inspect(s.memory(), now);
    }
    let result = s.transaction(|m| mutate(command, m, &args[3..], now))?;
    println!("{result} generation={}", s.recovery().generation);
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("wmem: {error}");
        std::process::exit(match error {
            Error::Corrupt(_) => 2,
            Error::Busy => 3,
            Error::Poisoned => 4,
            _ => 1,
        });
    }
}
