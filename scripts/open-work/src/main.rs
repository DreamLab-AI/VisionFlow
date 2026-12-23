//! Validates the estate open-work register and generates its views.
//!
//! The register (`register.jsonl`) is the one record of open, parked and
//! recently closed work across the estate. Each line is one item with one
//! canonical id. `seams.json` beside it defines the components and the seams
//! (contracts between components) an item may be filed under. A component
//! listed under `retired` stays valid on items (their history must still
//! resolve) and is labelled "(retired)" wherever a view names it.
//!
//! An item's `verified` record carries a date, who checked and how, and may
//! carry `commit`, a map of component to the commit sha the check read. A live
//! item checked more than 30 days before the register's newest check is listed
//! on the front page as due a re-check; that is reported, never a failure.
//!
//! ```text
//! open-work <dir>                 regenerate <dir>/README.md and <dir>/by-seam.md
//! open-work <dir> --check         validate, and fail if either view is stale
//! open-work <dir> --board <file>  also write the VisionClaw and Stratum board
//! ```
//!
//! Views are never edited by hand: change the register and run this tool.

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::{env, fs, path::Path, process::ExitCode};

const KINDS: &[&str] = &["todo", "finding", "duplicate", "parked", "gap"];
const STATUSES: &[&str] = &[
    "open",
    "fixed-on-branch",
    "unverified",
    "parked",
    "fixed",
    "not-a-defect",
    "overtaken",
];
const BLOCKERS: &[&str] = &[
    "owner-decision",
    "owner-act",
    "engineering",
    "deployment",
    "device",
    "external",
    "stale",
    "untriaged",
];
/// A live item whose check is older than this, counted back from the newest
/// check anywhere in the register, is listed as due a re-check.
const STALE_AFTER_DAYS: i64 = 30;
/// Components whose live items make up the board written by `--board`.
/// Agentbox is retired; its few live items are what still has to move or be
/// decided.
const BOARD_COMPONENTS: &[&str] = &["visionclaw", "stratum", "agentbox"];

/// One register line, with the fields the views need pulled out.
struct Item {
    id: String,
    aliases: Vec<String>,
    title: String,
    kind: String,
    components: Vec<String>,
    seam: String,
    blocker: String,
    status: String,
    checked: String,
    method: String,
    fix_branch: String,
    related: Vec<String>,
}

impl Item {
    /// Open work whose state was established by a check, not carried from a list.
    fn live(&self) -> bool {
        self.status == "open" || self.status == "fixed-on-branch"
    }
    fn closed(&self) -> bool {
        matches!(self.status.as_str(), "fixed" | "not-a-defect" | "overtaken")
    }
    fn waits_on_owner(&self) -> bool {
        self.live() && (self.blocker == "owner-decision" || self.blocker == "owner-act")
    }
}

struct Seam {
    id: String,
    title: String,
    between: Vec<String>,
    contract: String,
}

/// What `seams.json` defines: the components (some retired) and the seams.
struct Schema {
    components: Vec<String>,
    retired: Vec<String>,
    seams: Vec<Seam>,
}

impl Schema {
    /// A component's name as views print it.
    fn label(&self, c: &str) -> String {
        if self.retired.iter().any(|r| r == c) {
            format!("{c} (retired)")
        } else {
            c.to_string()
        }
    }
    fn labels(&self, cs: &[String]) -> String {
        cs.iter()
            .map(|c| self.label(c))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn text(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string()
}

fn list(v: &Value, key: &str) -> Vec<String> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

/// Days since 1970-01-01 of a valid `YYYY-MM-DD` proleptic Gregorian date.
fn day_number(s: &str) -> Option<i64> {
    if !is_date(s) {
        return None;
    }
    let y: i64 = s[0..4].parse().ok()?;
    let m: i64 = s[5..7].parse().ok()?;
    let d: i64 = s[8..10].parse().ok()?;
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let month_len = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&m) || d < 1 || d > month_len[(m - 1) as usize] {
        return None;
    }
    // Days from civil (H. Hinnant's algorithm), with March as the first month.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// The `YYYY-MM-DD` date of a day number (the inverse of `day_number`).
fn civil_date(z: i64) -> String {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn is_sha(s: &str) -> bool {
    (7..=40).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// The newest check in the register: the date staleness is counted back from.
/// Taken from the register, not the clock, so the generated views do not
/// change by themselves from one day to the next.
fn as_of(items: &[Item]) -> Option<&str> {
    items.iter().map(|i| i.checked.as_str()).max()
}

/// Live items checked more than `STALE_AFTER_DAYS` before `as_of`, with their age in days.
fn due_for_recheck<'a>(items: &'a [Item], as_of: &str) -> Vec<(&'a Item, i64)> {
    let Some(now) = day_number(as_of) else {
        return Vec::new();
    };
    items
        .iter()
        .filter(|i| i.live())
        .filter_map(|i| day_number(&i.checked).map(|d| (i, now - d)))
        .filter(|(_, age)| *age > STALE_AFTER_DAYS)
        .collect()
}

/// Reads `seams.json`: the allowed components, the retired ones, and the seams in display order.
fn load_seams(dir: &Path) -> Result<Schema, String> {
    let raw = fs::read_to_string(dir.join("seams.json")).map_err(|e| format!("seams.json: {e}"))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("seams.json: {e}"))?;
    let components = list(&v, "components");
    let retired = list(&v, "retired");
    let seams: Vec<Seam> = v
        .get("seams")
        .and_then(Value::as_array)
        .ok_or("seams.json: no `seams` array")?
        .iter()
        .map(|s| Seam {
            id: text(s, "id"),
            title: text(s, "title"),
            between: list(s, "between"),
            contract: text(s, "contract"),
        })
        .collect();
    if components.is_empty() || seams.is_empty() {
        return Err("seams.json: `components` and `seams` must both be non-empty".into());
    }
    if !seams.iter().any(|s| s.id == "none") {
        return Err("seams.json: a seam with id `none` is required".into());
    }
    let mut problems = Vec::new();
    for r in &retired {
        if !components.contains(r) {
            problems.push(format!("retired component `{r}` is not in `components`"));
        }
    }
    for s in &seams {
        for c in &s.between {
            if !components.contains(c) {
                problems.push(format!(
                    "seam `{}` names component `{c}`, which is not in `components`",
                    s.id
                ));
            }
        }
    }
    if !problems.is_empty() {
        return Err(format!("seams.json: {}", problems.join("; ")));
    }
    Ok(Schema {
        components,
        retired,
        seams,
    })
}

/// Reads and validates the register. Every problem is reported, not only the first.
fn load_register(dir: &Path, schema: &Schema) -> Result<Vec<Item>, Vec<String>> {
    let (components, seams) = (&schema.components, &schema.seams);
    let raw = match fs::read_to_string(dir.join("register.jsonl")) {
        Ok(r) => r,
        Err(e) => return Err(vec![format!("register.jsonl: {e}")]),
    };
    let mut errors = Vec::new();
    let mut items = Vec::new();
    let mut names: BTreeMap<String, usize> = BTreeMap::new();
    for (n, line) in raw
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let at = n + 1;
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                errors.push(format!("line {at}: not JSON: {e}"));
                continue;
            }
        };
        let verified = v.get("verified").cloned().unwrap_or(Value::Null);
        let item = Item {
            id: text(&v, "id"),
            aliases: list(&v, "aliases"),
            title: text(&v, "title"),
            kind: text(&v, "kind"),
            components: list(&v, "components"),
            seam: text(&v, "seam"),
            blocker: text(&v, "blocker"),
            status: text(&v, "status"),
            checked: text(&verified, "date"),
            method: text(&verified, "method"),
            fix_branch: text(&v, "fix_branch"),
            related: list(&v, "related"),
        };
        let who = if item.id.is_empty() {
            format!("line {at}")
        } else {
            item.id.clone()
        };
        if item.id.is_empty() {
            errors.push(format!("line {at}: no id"));
        }
        if item.title.is_empty() {
            errors.push(format!("{who}: no title"));
        }
        if !KINDS.contains(&item.kind.as_str()) {
            errors.push(format!(
                "{who}: kind `{}` is not one of {KINDS:?}",
                item.kind
            ));
        }
        if !STATUSES.contains(&item.status.as_str()) {
            errors.push(format!(
                "{who}: status `{}` is not one of {STATUSES:?}",
                item.status
            ));
        }
        if !BLOCKERS.contains(&item.blocker.as_str()) {
            errors.push(format!(
                "{who}: blocker `{}` is not one of {BLOCKERS:?}",
                item.blocker
            ));
        }
        if !seams.iter().any(|s| s.id == item.seam) {
            errors.push(format!(
                "{who}: seam `{}` is not defined in seams.json",
                item.seam
            ));
        }
        if item.components.is_empty() {
            errors.push(format!("{who}: no components"));
        }
        for c in &item.components {
            if !components.contains(c) {
                errors.push(format!(
                    "{who}: component `{c}` is not defined in seams.json"
                ));
            }
        }
        if !is_date(&item.checked) {
            errors.push(format!(
                "{who}: verified.date `{}` is not YYYY-MM-DD",
                item.checked
            ));
        }
        if item.method.is_empty() {
            errors.push(format!(
                "{who}: verified.method is empty; say how the state is known"
            ));
        }
        match verified.get("commit") {
            None => {}
            Some(Value::Object(map)) => {
                for (repo, sha) in map {
                    if !components.contains(repo) {
                        errors.push(format!(
                            "{who}: verified.commit names `{repo}`, which is not a component in seams.json"
                        ));
                    }
                    match sha.as_str() {
                        Some(s) if is_sha(s) => {}
                        _ => errors.push(format!(
                            "{who}: verified.commit[{repo}] `{}` is not a commit sha (7 to 40 lower-case hex digits)",
                            sha.as_str().unwrap_or(&sha.to_string())
                        )),
                    }
                }
            }
            Some(_) => errors.push(format!(
                "{who}: verified.commit must be an object mapping a component to the commit sha the check read"
            )),
        }
        for name in std::iter::once(&item.id).chain(item.aliases.iter()) {
            if name.is_empty() {
                continue;
            }
            if let Some(first) = names.insert(name.clone(), at) {
                errors.push(format!(
                    "{who}: `{name}` is already an id or alias on line {first}"
                ));
            }
        }
        items.push(item);
    }
    let ids: BTreeSet<&str> = items.iter().map(|i| i.id.as_str()).collect();
    for item in &items {
        for r in &item.related {
            if !ids.contains(r.as_str()) {
                errors.push(format!(
                    "{}: related `{r}` is not an id in the register",
                    item.id
                ));
            }
        }
    }
    // Views regenerated from nothing agree with nothing, so an empty register
    // would otherwise pass as clean. It is the estate's one record of open work.
    if items.is_empty() && errors.is_empty() {
        errors.push(
            "register.jsonl holds no items: an empty register is refused, not read as no open work"
                .into(),
        );
    }
    if errors.is_empty() {
        Ok(items)
    } else {
        Err(errors)
    }
}

/// Makes free text safe inside a Markdown table cell.
fn cell(s: &str) -> String {
    s.replace('|', "/").replace(['\n', '\r'], " ")
}

fn id_cell(i: &Item) -> String {
    if i.aliases.is_empty() {
        cell(&i.id)
    } else {
        format!("{} (also {})", cell(&i.id), cell(&i.aliases.join(", ")))
    }
}

fn state_cell(i: &Item) -> String {
    match (i.status.as_str(), i.fix_branch.is_empty()) {
        ("fixed-on-branch", false) => {
            format!("fixed on an unmerged branch: {}", cell(&i.fix_branch))
        }
        ("fixed-on-branch", true) => "fixed on an unmerged branch".to_string(),
        (s, _) => s.to_string(),
    }
}

fn blocker_label(b: &str) -> &str {
    match b {
        "owner-decision" => "Waiting on an owner decision",
        "owner-act" => "Waiting on an owner act",
        "engineering" => "Ordinary engineering: can start now",
        "deployment" => "Needs a live deployment",
        "device" => "Needs a device",
        "external" => "Waiting on an external party",
        "stale" => "Stale: close or reword",
        _ => "Not yet triaged",
    }
}

const GENERATED: &str = "<!-- Generated by scripts/open-work from register.jsonl. Do not edit: change the register and regenerate. -->";

fn live_table(out: &mut String, items: &[&Item], with_seam: bool, schema: &Schema) {
    let seam_head = if with_seam { " Seam |" } else { "" };
    let seam_rule = if with_seam { "---|" } else { "" };
    let _ = writeln!(
        out,
        "| Id | Item |{seam_head} Components | Blocked by | State | Checked |"
    );
    let _ = writeln!(out, "|---|---|{seam_rule}---|---|---|---|");
    for i in items {
        let seam = if with_seam {
            format!(" {} |", i.seam)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "| {} | {} |{seam} {} | {} | {} | {} |",
            id_cell(i),
            cell(&i.title),
            schema.labels(&i.components),
            i.blocker,
            state_cell(i),
            i.checked
        );
    }
    out.push('\n');
}

fn unverified_table(out: &mut String, items: &[&Item], schema: &Schema) {
    let _ = writeln!(out, "| Id | Item | Components | Kind | Last recorded |");
    let _ = writeln!(out, "|---|---|---|---|---|");
    for i in items {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} |",
            id_cell(i),
            cell(&i.title),
            schema.labels(&i.components),
            i.kind,
            i.checked
        );
    }
    out.push('\n');
}

fn readme(items: &[Item], schema: &Schema) -> String {
    let (components, seams) = (&schema.components, &schema.seams);
    let mut o = String::new();
    let count = |f: &dyn Fn(&Item) -> bool| items.iter().filter(|i| f(i)).count();
    let live = count(&|i| i.live());
    let unverified = count(&|i| i.status == "unverified");
    let parked = count(&|i| i.status == "parked");
    let closed = count(&|i| i.closed());
    let newest = as_of(items).unwrap_or("");
    let due = due_for_recheck(items, newest);
    let _ = writeln!(o, "{GENERATED}\n\n# Open work across the estate\n");
    let _ = writeln!(o, "One register for every open, parked and recently closed item in the estate. It replaces the to-do board, the audit findings index, the duplicate-implementations report and the open rows of the gap and park registers as the place where status is kept. Each item has one id; ids it carried in the older lists are kept as aliases.\n");
    let _ = writeln!(o, "Items are filed by **seam**: the contract between components that would have to hold, or be tested, for the item to close. An item that concerns one component alone is filed as inside that component. The seams are defined in [seams.json](seams.json) and listed in [by seam](by-seam.md).\n");
    let _ = writeln!(o, "## How to use this\n");
    let _ = writeln!(o, "- **To see what needs a decision,** read the next section. Answer in a pull request or in a session; an agent records the answer in the register.");
    let _ = writeln!(o, "- **To change an item,** edit its line in [register.jsonl](register.jsonl) and run `cargo run --locked --manifest-path scripts/open-work/Cargo.toml -- docs/open-work`. A fix updates its item in the same pull request.");
    let _ = writeln!(o, "- **To add an item,** append a line. The gate refuses an id or alias used twice, a seam or component not in seams.json, and a state with no date or method.");
    let _ = writeln!(o, "- **Do not edit this page or [by seam](by-seam.md).** They are generated, and the gate fails when they differ from the register.");
    let _ = writeln!(o, "- **A row closed as `fixed` is merged.** Whether the fix is released or running is tracked by one open row for each release, tag or restart, not by reopening each finding. A row updated from 23 December 2026 on stays open, blocked by `deployment`, while its fix is merged but not running; that includes a row whose details are held outside this register. Rows closed before then stay closed.\n");
    let _ = writeln!(o, "## Counts\n");
    let _ = writeln!(o, "| State | Items | Meaning |\n|---|---|---|");
    let _ = writeln!(o, "| Live | {live} | Open, or fixed on a branch that is not merged, as established by a check on the date shown |");
    let _ = writeln!(o, "| Live, due a re-check | {} | Live items last checked more than {STALE_AFTER_DAYS} days before the register's newest check ({newest}). Included in Live |", due.len());
    let _ = writeln!(o, "| Unverified | {unverified} | Recorded as open in an older list and not re-checked since. Not known to be open |");
    let _ = writeln!(
        o,
        "| Parked | {parked} | Deliberately set aside with a re-open trigger |"
    );
    let _ = writeln!(o, "| Closed | {closed} | Fixed, overtaken, or found not to be a defect. Kept so the id still resolves |\n");

    let owner: Vec<&Item> = items.iter().filter(|i| i.waits_on_owner()).collect();
    // One queue, not one table per blocker: an act that fixes something live
    // today has to be able to come before a decision. The order is the
    // register's line order, so whoever keeps the register sets it.
    let decisions = owner
        .iter()
        .filter(|i| i.blocker == "owner-decision")
        .count();
    let _ = writeln!(o, "## Waiting on the owner ({})\n", owner.len());
    if !owner.is_empty() {
        let _ = writeln!(o, "One queue, in the order to take it: {decisions} decisions and {} acts. The order is the order of the lines in the register; the \"Blocked by\" column says whether each row is a decision or an act.\n", owner.len() - decisions);
        live_table(&mut o, &owner, true, schema);
    }

    let _ = writeln!(o, "## Due a re-check ({})\n", due.len());
    if due.is_empty() {
        let _ = writeln!(o, "None. Every live item was checked within {STALE_AFTER_DAYS} days of the register's newest check ({newest}).\n");
    } else {
        let _ = writeln!(o, "Live items whose last check is more than {STALE_AFTER_DAYS} days older than the register's newest check ({newest}). Their state is probably still right, but nobody has looked recently: re-check each against its repository and update its `verified` record. This list never fails the gate.\n");
        let _ = writeln!(
            o,
            "| Id | Item | Components | Checked | Days before {newest} |\n|---|---|---|---|---|"
        );
        for (i, age) in &due {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {} | {age} |",
                id_cell(i),
                cell(&i.title),
                schema.labels(&i.components),
                i.checked
            );
        }
        o.push('\n');
    }

    let _ = writeln!(o, "## By seam\n");
    let _ = writeln!(
        o,
        "| Seam | Between | Live | Unverified |\n|---|---|---|---|"
    );
    for s in seams {
        let l = count(&|i| i.seam == s.id && i.live());
        let u = count(&|i| i.seam == s.id && i.status == "unverified");
        let between = if s.between.is_empty() {
            "one component".to_string()
        } else {
            schema.labels(&s.between)
        };
        let _ = writeln!(
            o,
            "| [{}](by-seam.md#{}) | {between} | {l} | {u} |",
            s.title, s.id
        );
    }
    let _ = writeln!(o, "\n## By component\n");
    let _ = writeln!(
        o,
        "An item that touches two components is counted under both.\n"
    );
    let _ = writeln!(o, "| Component | Live, on a seam | Live, inside the component | Unverified |\n|---|---|---|---|");
    for c in components {
        let has = |i: &Item| i.components.contains(c);
        let on = count(&|i| has(i) && i.live() && i.seam != "none");
        let inside = count(&|i| has(i) && i.live() && i.seam == "none");
        let u = count(&|i| has(i) && i.status == "unverified");
        if on + inside + u > 0 {
            let _ = writeln!(o, "| {} | {on} | {inside} | {u} |", schema.label(c));
        }
    }
    let _ = writeln!(o, "\n## Live work by what blocks it\n");
    let _ = writeln!(o, "| Blocked by | Items |\n|---|---|");
    for b in BLOCKERS {
        let n = count(&|i| i.live() && i.blocker == *b);
        if n > 0 {
            let _ = writeln!(o, "| {} | {n} |", blocker_label(b));
        }
    }
    let parked_rows: Vec<&Item> = items.iter().filter(|i| i.status == "parked").collect();
    if !parked_rows.is_empty() {
        let _ = writeln!(o, "\n## Parked\n");
        let _ = writeln!(
            o,
            "| Id | What | Components | Recorded |\n|---|---|---|---|"
        );
        for i in parked_rows {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {} |",
                id_cell(i),
                cell(&i.title),
                schema.labels(&i.components),
                i.checked
            );
        }
    }
    o
}

fn by_seam(items: &[Item], schema: &Schema) -> String {
    let (components, seams) = (&schema.components, &schema.seams);
    let mut o = String::new();
    let _ = writeln!(o, "{GENERATED}\n\n# Open work by seam\n");
    let _ = writeln!(o, "A seam is a contract between components. Each section states the contract, then lists the live items filed under it, then the items an older list recorded as open that nobody has re-checked. Counts and the owner's decision queue are on the [front page](README.md).\n");
    for s in seams {
        let mine: Vec<&Item> = items.iter().filter(|i| i.seam == s.id).collect();
        let live: Vec<&Item> = mine.iter().copied().filter(|i| i.live()).collect();
        let unverified: Vec<&Item> = mine
            .iter()
            .copied()
            .filter(|i| i.status == "unverified")
            .collect();
        let closed = mine.iter().filter(|i| i.closed()).count();
        let _ = writeln!(o, "<a id=\"{}\"></a>\n\n## {}\n", s.id, s.title);
        let _ = writeln!(o, "{}\n", s.contract);
        if !s.between.is_empty() {
            let _ = writeln!(o, "Between: {}.\n", schema.labels(&s.between));
        }
        let _ = writeln!(
            o,
            "{} live, {} unverified, {} closed.\n",
            live.len(),
            unverified.len(),
            closed
        );
        if s.id != "none" {
            if !live.is_empty() {
                let _ = writeln!(o, "### Live\n");
                live_table(&mut o, &live, false, schema);
            }
            if !unverified.is_empty() {
                let _ = writeln!(o, "### Recorded as open, not re-checked\n");
                unverified_table(&mut o, &unverified, schema);
            }
            continue;
        }
        for c in components {
            let l: Vec<&Item> = live
                .iter()
                .copied()
                .filter(|i| i.components.first() == Some(c))
                .collect();
            let u: Vec<&Item> = unverified
                .iter()
                .copied()
                .filter(|i| i.components.first() == Some(c))
                .collect();
            if l.is_empty() && u.is_empty() {
                continue;
            }
            let _ = writeln!(o, "### {}\n", schema.label(c));
            if !l.is_empty() {
                live_table(&mut o, &l, false, schema);
            }
            if !u.is_empty() {
                let _ = writeln!(o, "Recorded as open, not re-checked:\n");
                unverified_table(&mut o, &u, schema);
            }
        }
    }
    o
}

fn board(items: &[Item], schema: &Schema) -> String {
    let mut o = String::new();
    let rows: Vec<&Item> = items
        .iter()
        .filter(|i| {
            i.live()
                && i.components
                    .iter()
                    .any(|c| BOARD_COMPONENTS.contains(&c.as_str()))
        })
        .collect();
    let unverified = items
        .iter()
        .filter(|i| {
            i.status == "unverified"
                && i.components
                    .iter()
                    .any(|c| BOARD_COMPONENTS.contains(&c.as_str()))
        })
        .count();
    let _ = writeln!(o, "<!-- Generated by VisionFlow scripts/open-work from docs/open-work/register.jsonl. Do not edit: change the register in VisionFlow and regenerate. -->\n");
    let _ = writeln!(o, "# Unified TODO: VisionClaw and Stratum\n");
    let _ = writeln!(o, "**This page is generated.** It is the view of the [estate open-work register](https://github.com/DreamLab-AI/VisionFlow/blob/main/docs/open-work/README.md) for items that touch VisionClaw or Stratum. Stratum replaced Agentbox in December 2026: an item that still names Agentbox is about something left to move or decide. To change a row, change its line in the register in the VisionFlow repository; do not edit this file.\n");
    let _ = writeln!(o, "{} live items, grouped by what blocks them. A further {unverified} items touching these components were recorded as open in older lists and have not been re-checked; they are in the register's [by-seam view](https://github.com/DreamLab-AI/VisionFlow/blob/main/docs/open-work/by-seam.md), not here.\n", rows.len());
    let _ = writeln!(o, "The board's history from 7 September to 15 November 2026, with the definition of each row id, is in the [archived board](archive/TODO-unified-2026-09-07-to-2026-11-15.md).\n");
    for b in BLOCKERS {
        let group: Vec<&Item> = rows.iter().copied().filter(|i| i.blocker == *b).collect();
        if group.is_empty() {
            continue;
        }
        let _ = writeln!(o, "## {} ({})\n", blocker_label(b), group.len());
        live_table(&mut o, &group, true, schema);
    }
    o
}

/// Writes `content` to `path`, or with `check` reports whether it already matches.
fn emit(path: &Path, content: &str, check: bool) -> Result<(), String> {
    if check {
        let current = fs::read_to_string(path).unwrap_or_default();
        if current != content {
            return Err(format!(
                "{} is stale: regenerate it from the register",
                path.display()
            ));
        }
        return Ok(());
    }
    fs::write(path, content).map_err(|e| format!("{}: {e}", path.display()))
}

fn run(args: &[String]) -> Result<String, Vec<String>> {
    let mut dir = None;
    let mut check = false;
    let mut board_path = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--check" => check = true,
            "--board" => board_path = it.next().cloned(),
            other if dir.is_none() && !other.starts_with("--") => dir = Some(other.to_string()),
            other => return Err(vec![format!("unexpected argument `{other}`")]),
        }
    }
    let dir =
        dir.ok_or_else(|| vec!["usage: open-work <dir> [--check] [--board <file>]".to_string()])?;
    let dir = Path::new(&dir);
    let schema = load_seams(dir).map_err(|e| vec![e])?;
    let items = load_register(dir, &schema)?;
    let mut errors = Vec::new();
    for (name, content) in [
        ("README.md", readme(&items, &schema)),
        ("by-seam.md", by_seam(&items, &schema)),
    ] {
        if let Err(e) = emit(&dir.join(name), &content, check) {
            errors.push(e);
        }
    }
    if let Some(p) = board_path {
        if let Err(e) = emit(Path::new(&p), &board(&items, &schema), check) {
            errors.push(e);
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let live = items.iter().filter(|i| i.live()).count();
    // The views count staleness from the register's newest check so that they
    // are reproducible; the clock is consulted only for this advisory line.
    let today = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| civil_date((d.as_secs() / 86_400) as i64))
        .unwrap_or_default();
    let late = due_for_recheck(&items, &today).len();
    if late > 0 {
        eprintln!("open-work: note: {late} live item(s) were last checked more than {STALE_AFTER_DAYS} days before today ({today}); see \"Due a re-check\" on the front page");
    }
    Ok(format!(
        "open-work: {} items, {live} live, {} seams, {}",
        items.len(),
        schema.seams.len(),
        if check {
            "views up to date"
        } else {
            "views written"
        }
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(errors) => {
            for e in &errors {
                eprintln!("open-work: {e}");
            }
            eprintln!("open-work: {} problem(s)", errors.len());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEAMS: &str = r#"{"components":["a","b"],"seams":[{"id":"wire","title":"Wire","between":["a","b"],"contract":"A and B agree."},{"id":"none","title":"Inside","between":[],"contract":"One component."}]}"#;

    fn line(id: &str, extra: &str) -> String {
        format!(
            r#"{{"id":"{id}","aliases":[],"title":"t","kind":"todo","components":["a"],"seam":"wire","blocker":"engineering","status":"open","verified":{{"date":"2026-11-15","method":"checked"}},"related":[]{extra}}}"#
        )
    }

    fn dir_with(register: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = env::temp_dir().join(format!("open-work-test-{}-{n}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("seams.json"), SEAMS).unwrap();
        fs::write(d.join("register.jsonl"), register).unwrap();
        d
    }

    fn problems(register: &str) -> Vec<String> {
        let d = dir_with(register);
        let schema = load_seams(&d).unwrap();
        load_register(&d, &schema).err().unwrap_or_default()
    }

    #[test]
    fn a_valid_register_has_no_problems() {
        assert!(problems(&format!("{}\n{}\n", line("X-1", ""), line("X-2", ""))).is_empty());
    }

    #[test]
    fn an_id_used_twice_is_refused() {
        let p = problems(&format!("{}\n{}\n", line("X-1", ""), line("X-1", "")));
        assert!(
            p.iter().any(|e| e.contains("already an id or alias")),
            "{p:?}"
        );
    }

    #[test]
    fn an_alias_that_is_another_items_id_is_refused() {
        let aliased = line("X-2", "").replace(r#""aliases":[]"#, r#""aliases":["X-1"]"#);
        let p = problems(&format!("{}\n{aliased}\n", line("X-1", "")));
        assert!(p.iter().any(|e| e.contains("`X-1` is already")), "{p:?}");
    }

    #[test]
    fn an_undefined_seam_or_component_is_refused() {
        let bad = line("X-1", "")
            .replace(r#""seam":"wire""#, r#""seam":"nope""#)
            .replace(r#"["a"]"#, r#"["z"]"#);
        let p = problems(&format!("{bad}\n"));
        assert!(p.iter().any(|e| e.contains("seam `nope`")), "{p:?}");
        assert!(p.iter().any(|e| e.contains("component `z`")), "{p:?}");
    }

    #[test]
    fn a_state_without_a_date_or_method_is_refused() {
        let bad = line("X-1", "")
            .replace("2026-11-15", "yesterday")
            .replace(r#""method":"checked""#, r#""method":"""#);
        let p = problems(&format!("{bad}\n"));
        assert!(p.iter().any(|e| e.contains("not YYYY-MM-DD")), "{p:?}");
        assert!(
            p.iter().any(|e| e.contains("verified.method is empty")),
            "{p:?}"
        );
    }

    #[test]
    fn a_related_id_must_exist() {
        let bad = line("X-1", "").replace(r#""related":[]"#, r#""related":["X-9"]"#);
        assert!(problems(&format!("{bad}\n"))
            .iter()
            .any(|e| e.contains("related `X-9`")));
    }

    #[test]
    fn check_fails_on_a_stale_view_and_passes_once_regenerated() {
        let d = dir_with(&format!("{}\n", line("X-1", "")));
        let arg = vec![d.to_string_lossy().to_string()];
        let mut checked = arg.clone();
        checked.push("--check".into());
        assert!(run(&checked).is_err(), "no views yet, so --check must fail");
        run(&arg).unwrap();
        run(&checked).unwrap();
        fs::write(
            d.join("register.jsonl"),
            format!(
                "{}\n",
                line("X-1", "").replace(r#""title":"t""#, r#""title":"changed""#)
            ),
        )
        .unwrap();
        assert!(
            run(&checked).is_err(),
            "the register changed, so the views are stale"
        );
    }

    const SEAMS_RETIRED: &str = r#"{"components":["a","b","old"],"retired":["old"],"seams":[{"id":"wire","title":"Wire","between":["a","old"],"contract":"A and the old one agree."},{"id":"none","title":"Inside","between":[],"contract":"One component."}]}"#;

    fn schema_problem(seams: &str) -> String {
        let d = dir_with("");
        fs::write(d.join("seams.json"), seams).unwrap();
        load_seams(&d).err().unwrap_or_default()
    }

    #[test]
    fn a_retired_component_stays_valid_and_is_labelled() {
        let d = dir_with(&format!(
            "{}\n",
            line("X-1", "").replace(r#"["a"]"#, r#"["old"]"#)
        ));
        fs::write(d.join("seams.json"), SEAMS_RETIRED).unwrap();
        let schema = load_seams(&d).unwrap();
        let items = load_register(&d, &schema).unwrap();
        let page = readme(&items, &schema);
        assert!(page.contains("| old (retired) |"), "{page}");
        assert!(page.contains("a, old (retired)"), "{page}");
        let seam_page = by_seam(&items, &schema);
        assert!(
            seam_page.contains("Between: a, old (retired)."),
            "{seam_page}"
        );
    }

    #[test]
    fn a_retired_component_must_be_defined() {
        let e = schema_problem(&SEAMS.replace(r#""seams""#, r#""retired":["gone"],"seams""#));
        assert!(e.contains("retired component `gone`"), "{e}");
    }

    #[test]
    fn a_seam_between_an_undefined_component_is_refused() {
        let e =
            schema_problem(&SEAMS.replace(r#"["a","b"],"contract""#, r#"["a","zz"],"contract""#));
        assert!(e.contains("seam `wire` names component `zz`"), "{e}");
    }

    #[test]
    fn verified_commit_is_an_optional_map_of_repository_to_sha() {
        let with = |commit: &str| {
            line("X-1", "").replace(
                r#""method":"checked"}"#,
                &format!(r#""method":"checked","commit":{commit}}}"#),
            )
        };
        assert!(problems(&format!(
            "{}\n",
            with(r#"{"a":"0123abc","b":"0123456789abcdef0123456789abcdef01234567"}"#)
        ))
        .is_empty());
        let p = problems(&format!("{}\n", with(r#""0123abc""#)));
        assert!(
            p.iter()
                .any(|e| e.contains("verified.commit must be an object")),
            "{p:?}"
        );
        let p = problems(&format!("{}\n", with(r#"{"zz":"0123abc"}"#)));
        assert!(
            p.iter().any(|e| e.contains("verified.commit names `zz`")),
            "{p:?}"
        );
        let p = problems(&format!("{}\n", with(r#"{"a":"main"}"#)));
        assert!(
            p.iter()
                .any(|e| e.contains("verified.commit[a] `main` is not a commit sha")),
            "{p:?}"
        );
    }

    #[test]
    fn day_numbers_follow_the_calendar() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(
            day_number("2026-12-20").unwrap() - day_number("2026-11-20").unwrap(),
            30
        );
        assert_eq!(
            day_number("2024-03-01").unwrap() - day_number("2024-02-28").unwrap(),
            2
        );
        assert_eq!(day_number("2026-02-30"), None);
        assert_eq!(civil_date(day_number("2026-12-20").unwrap()), "2026-12-20");
    }

    #[test]
    fn a_live_item_checked_over_thirty_days_before_the_newest_check_is_due() {
        let old = line("X-1", "");
        let edge = line("X-2", "").replace("2026-11-15", "2026-11-20");
        let newest = line("X-3", "").replace("2026-11-15", "2026-12-20");
        let closed = line("X-4", "")
            .replace(r#""status":"open""#, r#""status":"fixed""#)
            .replace("2026-11-15", "2026-01-01");
        let d = dir_with(&format!("{old}\n{edge}\n{newest}\n{closed}\n"));
        let schema = load_seams(&d).unwrap();
        let items = load_register(&d, &schema).unwrap();
        let page = readme(&items, &schema);
        assert!(page.contains("## Due a re-check (1)"), "{page}");
        assert!(page.contains("| Live, due a re-check | 1 |"), "{page}");
        assert!(page.contains("| X-1 | t | a | 2026-11-15 | 35 |"), "{page}");
        assert!(
            !page.contains("| X-2 | t | a | 2026-11-20 |"),
            "exactly 30 days is not due: {page}"
        );
        let arg = vec![d.to_string_lossy().to_string()];
        run(&arg).unwrap();
        let mut checked = arg.clone();
        checked.push("--check".into());
        assert!(
            run(&checked).is_ok(),
            "an item due a re-check must not fail the gate"
        );
    }

    #[test]
    fn unverified_items_are_not_counted_as_live() {
        let u = line("X-2", "").replace(r#""status":"open""#, r#""status":"unverified""#);
        let d = dir_with(&format!("{}\n{u}\n", line("X-1", "")));
        let schema = load_seams(&d).unwrap();
        let items = load_register(&d, &schema).unwrap();
        let page = readme(&items, &schema);
        assert!(page.contains("| Live | 1 |"), "{page}");
        assert!(page.contains("| Unverified | 1 |"), "{page}");
    }

    #[test]
    fn the_owner_queue_is_one_table_in_register_order_acts_and_decisions_mixed() {
        let act = line("X-1", "").replace("engineering", "owner-act");
        let decision = line("X-2", "").replace("engineering", "owner-decision");
        let act2 = line("X-3", "").replace("engineering", "owner-act");
        let other = line("X-4", "");
        let d = dir_with(&format!("{act}\n{decision}\n{act2}\n{other}\n"));
        let schema = load_seams(&d).unwrap();
        let items = load_register(&d, &schema).unwrap();
        let page = readme(&items, &schema);
        assert!(page.contains("## Waiting on the owner (3)"), "{page}");
        assert!(page.contains("1 decisions and 2 acts"), "{page}");
        let queue = &page[page.find("## Waiting on the owner").unwrap()
            ..page.find("## Due a re-check").unwrap()];
        let at = |id: &str| queue.find(&format!("| {id} |")).unwrap();
        assert!(at("X-1") < at("X-2") && at("X-2") < at("X-3"), "{queue}");
        assert!(!queue.contains("| X-4 |"), "{queue}");
        assert_eq!(queue.matches("| Id | Item |").count(), 1, "{queue}");
    }
}
