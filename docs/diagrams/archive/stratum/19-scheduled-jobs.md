---
id: FLOW-12
title: Scheduled jobs, calendar schedules, time zones and the one-job-at-a-time rule
area: stratum
governing: [../stratum/docs/expectations/step-4f.md, ../stratum/docs/expectations/step-4f-zones.md, ../stratum/docs/scheduled-jobs.md, ../stratum/docs/evidence/step-4/step-4f-slice-1-host-run.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D12, D15]
sources:
  - ../stratum/crates/stratum-controller/src/work/scheduler.rs
  - ../stratum/crates/stratum-controller/src/work/runner.rs
  - ../stratum/crates/stratum-controller/src/work/wake.rs
  - ../stratum/crates/stratum-controller/src/api/installations.rs
  - ../stratum/crates/stratum-store/src/schedule.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/job.rs
  - ../stratum/crates/stratum-store/src/lease.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-node-core/src/calendar.rs
  - ../stratum/crates/stratum-node-core/src/zone.rs
  - ../stratum/crates/stratum-node-core/src/schedule.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-node-cli/src/main.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/expectations/step-4f-zones.md
  - ../stratum/docs/scheduled-jobs.md
  - ../stratum/docs/evidence/step-4/step-4f-slice-1-host-run.md
  - ../stratum/docs/evidence/step-4f/alpha19-host-run.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/02-schedules-jobs-and-leases.md` (WK-02)."
---

## For developers

A member can install an application to run on a calendar: five cron fields, read in UTC or in an IANA zone, or on an interval of 300 to 604,800 seconds. The scheduler is a loop in the controller that looks every second, or on a wake, at every scheduled installation (`crates/stratum-controller/src/work/scheduler.rs:75`, `crates/stratum-controller/src/work/scheduler.rs:86-106`). The arithmetic of "when is the next occurrence" lives in `stratum-node-core` and reads no clock; the decision of what to do about the occurrences that passed lives in `stratum-store`, in one transaction per installation, with the controller's clock handed in (`crates/stratum-controller/src/work/scheduler.rs:22`, `crates/stratum-controller/src/work/runner.rs:180-193`, `crates/stratum-store/src/schedule.rs:729-796`). The rules the code enforces are five: an occurrence yields at most one job, because the job's period is its minute since the epoch and `(installation, period)` is unique (`crates/stratum-store/src/schema.rs:380`); at most the latest missed occurrence is made up (`crates/stratum-store/src/schedule.rs:210-259`); an installation never has two jobs in progress, and never two current leases (`crates/stratum-store/src/schedule.rs:569-571`, `crates/stratum-store/src/lease.rs:845-847`); a member holds at most a configured number of installations and running jobs (`crates/stratum-store/src/installation.rs:1020-1026`, `crates/stratum-store/src/lease.rs:848-851`); and a clock change in a zone is read by fixed rules, not by chance (`docs/expectations/step-4f-zones.md:19-20`).

Read this topic to learn: how the parts fit; how one occurrence becomes a job and then a lease; how a pass decides between idle, waiting, skipping and running; how a zone, a skipped hour and a repeated hour are read; the states of an installation's schedule and of a job; where each bound is checked and in what order; and who may reach what. Not covered: secrets and approved egress for a scheduled job (FLOW-13), the older interval work engine as first built (NODE-09, FLOW-07), and the lease, proxy and container launch that follow a claim.

## For the business

A member can ask the node to run an application at stated times, for example every weekday at 06:30 in their own time zone. The node makes at most one run for each time. If the node was down, or the member was suspended, across several times, it makes up only the latest one and records how many it passed over; it never fires a burst. It never starts a second run of the same installation while one is waiting or going, so a slow job delays the next one instead of piling up behind it. A member can pause and resume the schedule, and can still run the job by hand while it is paused.

The administrator sets three limits in the node's configuration: how many installations a member may hold, the closest two runs may be, and how many job slots one member may use at once. Raising the closest-runs limit changes nothing already installed. An application's author can ask for a larger gap and can insist that the job never runs late. Two honest limits: a zone's clock changes can make a daily schedule run twice in 23 hours once a year, which a floor of a day refuses, and the zone feature has not yet been seen across a real clock change on a host.

## FLOW-12.1 What the schedule half is made of

```mermaid
flowchart TB
    subgraph member["member's machine"]
        CLI["stratum app install, schedule, run<br/>zone kept unless --tz is given<br/>crates/stratum-node-cli/src/main.rs:2190-2200"]
    end
    subgraph edge["node edge"]
        GT["gate: tenant route path and member checks,<br/>forwarded to tenant.sock<br/>crates/stratum-gate/src/handler.rs:315"]
    end
    subgraph ctl["controller"]
        RT["tenant routes: install, schedule, run<br/>crates/stratum-controller/src/api/installations.rs:1551-1555"]
        BD["bounds read from live config at each use<br/>crates/stratum-controller/src/api/installations.rs:575-584"]
        SL["scheduler loop, every second or on a wake<br/>crates/stratum-controller/src/work/scheduler.rs:86-106"]
        CL["claims: eligible jobs, one claim at a time<br/>crates/stratum-controller/src/work/scheduler.rs:509-545"]
    end
    subgraph store["stratum-store, one SQLite file"]
        IN["installation row: cron, tz, policy, paused,<br/>cursor, revision<br/>crates/stratum-store/src/installation.rs:1042-1063"]
        CC["consider_calendar and consider_interval,<br/>one write transaction each<br/>crates/stratum-store/src/schedule.rs:729-796"]
        JB["job and lease rows, unique installation and period<br/>crates/stratum-store/src/schema.rs:380"]
    end
    subgraph core["stratum-node-core, no clock"]
        CS["CalendarSchedule: next_after, latest_at_or_before,<br/>occurrences_between, min_gap_from<br/>crates/stratum-node-core/src/calendar.rs:552-678"]
        ZN["bundled zone database, canonical names only<br/>crates/stratum-node-core/src/zone.rs:61-78"]
    end
    F13["secrets and egress for the job: FLOW-13"]
    CLI --> GT --> RT --> BD --> IN
    SL --> CC --> CS --> ZN
    CC --> IN
    CC --> JB
    SL --> CL --> JB
    CL --> F13
```

**What it shows.** There are two writers of jobs. A member's `run` goes through the tenant route and `run_installation` (`crates/stratum-store/src/job.rs:802-845`). The scheduler goes through `consider_calendar` for a calendar installation and `consider_interval` for an interval one, listed by separate queries (`crates/stratum-store/src/installation.rs:1911-1923`, `crates/stratum-store/src/installation.rs:2036-2050`). Both end in `insert_job`, which writes the `pending` row and `job.created` together (`crates/stratum-store/src/job.rs:665-700`). Each pass reads first and opens a write transaction only for an installation that has something due (`crates/stratum-controller/src/work/scheduler.rs:24-25`). The route reads the node's limits and the application's manifest when it is asked, so a changed limit applies to the next request and to no installation already made (`crates/stratum-controller/src/api/installations.rs:570-574`).

**Why it is this way.** The store is the one authority, and the controller process holds the only clock, so a test can move time and a restart loses nothing: the cursor and the job's unique key are in the file (`crates/stratum-store/src/schedule.rs:17-21`). The old interval pass keeps no cursor and reads the highest period that has a job instead (`crates/stratum-store/src/schedule.rs:38-40`).

**Invariant:** every state change a schedule causes writes its audit record in the transaction that makes it, and a refused request writes nothing (`docs/expectations/step-4f.md:90`).

**Invariant:** a member's `run` in the minute of a scheduled occurrence gets that occurrence's job, and the scheduler makes none for a minute that already has a job (`crates/stratum-store/src/job.rs:823-825`, `crates/stratum-store/src/schedule.rs:319-322`).

## FLOW-12.2 One occurrence to one job to one lease

```mermaid
sequenceDiagram
    participant SC as Scheduler
    participant DB as Store
    participant CAL as CalendarSchedule
    participant CLM as Claim path
    participant RN as Launch task
    SC->>SC: wake or one second tick (crates/stratum-controller/src/work/scheduler.rs:93-100)
    SC->>DB: with_store gives the controller clock reading (crates/stratum-controller/src/work/runner.rs:180-193)
    DB->>DB: list calendar installations that are due (crates/stratum-store/src/installation.rs:1911-1923)
    DB->>CAL: occurrences_between cursor and now, cap 1001 (crates/stratum-store/src/schedule.rs:218-223)
    CAL-->>DB: first, last, count, more
    alt a job of the installation is pending or running
        DB-->>SC: Waiting, cursor stays, nothing written (crates/stratum-store/src/schedule.rs:569-571)
    else nothing in progress
        DB->>DB: open the write transaction and decide again (crates/stratum-store/src/schedule.rs:740-741)
        DB->>DB: cursor to the latest occurrence (crates/stratum-store/src/schedule.rs:770)
        DB->>DB: pending job, period is the occurrence minute, scheduled_for set (crates/stratum-store/src/schedule.rs:319-337)
        DB->>DB: one schedule.missed for the rest (crates/stratum-store/src/schedule.rs:775-791)
        DB-->>SC: Moved with job and missed
    end
    SC->>DB: skip_late_jobs for skip jobs unclaimed after 300 s (crates/stratum-store/src/schedule.rs:928-964)
    SC->>CLM: eligible jobs, fewest running per member first (crates/stratum-store/src/job.rs:618-652)
    CLM->>CLM: wait until earlier leases of the installation are settled (crates/stratum-controller/src/work/scheduler.rs:418-429)
    CLM->>DB: claim_lease checks node, installation, member cap and lateness (crates/stratum-store/src/lease.rs:841-854)
    DB-->>CLM: lease claimed, job running
    CLM->>RN: spawn the launch, secrets and egress are FLOW-13 (crates/stratum-controller/src/work/scheduler.rs:539)
    Note over SC,RN: a required secret that is not set fails the job before any lease (crates/stratum-controller/src/work/scheduler.rs:394-411)
```

**What it shows.** The same pass runs the interval installations first and the calendar installations second, then claims (`crates/stratum-controller/src/work/scheduler.rs:109-117`). One installation's failure is logged and does not stop the others (`crates/stratum-controller/src/work/scheduler.rs:144-151`). The job made for an occurrence is claimed by a later step of the same pass or by the next tick, so a job normally starts within a second or two of its minute: on the host the delay from `scheduled_for` to `lease.started` was 0 or 1 second for all 24 jobs of the run (`docs/evidence/step-4/step-4f-slice-1-host-run.md:21`). The environment the job sees carries the occurrence as its period, and the start bound is the occurrence before it under the schedule now in force (`crates/stratum-controller/src/work/scheduler.rs:445-468`).

**Why it is this way.** The claim re-counts the node's, the installation's and the member's current leases in its own transaction, so two owners cannot race past a limit that the read found free (`crates/stratum-controller/src/work/scheduler.rs:33-35`). A claim waits, beyond the store's back-off, for the container of the installation's previous lease to be shown stopped, so the next job does not start while the last is still being stopped (`crates/stratum-controller/src/work/scheduler.rs:36-42`, `docs/expectations/step-4f.md:81`).

**Invariant:** an installation never has two current leases, whatever made its jobs. The claim refuses in its own transaction, and the list of jobs to claim leaves out an installation that holds one (`crates/stratum-store/src/lease.rs:845-847`, `crates/stratum-store/src/job.rs:636-638`).

**Invariant:** the scheduler's decision is made from a read and made again inside the write transaction, so a pass that comes late after a resume writes no second record (`crates/stratum-store/src/schedule.rs:741-743`, `docs/expectations/step-4f.md:84`).

**Debt:** the cost of the per-second pass on a store of live size is not measured. Every second each calendar installation is evaluated by a read, and a zoned one searches through the zone database (`crates/stratum-controller/src/work/scheduler.rs:75`, `crates/stratum-store/src/schedule.rs:566`). The contract says "no figure for the cost on a store of live size is claimed" (`docs/expectations/step-4f.md:102`).

## FLOW-12.3 What one pass decides for one calendar installation

```mermaid
flowchart TB
    S0["due: installation active, schedule not paused,<br/>owner active in its generation, application not disabled,<br/>key enabled<br/>crates/stratum-store/src/schedule.rs:88-92"]
    Q1{"cursor more than 300 s after now?<br/>crates/stratum-store/src/schedule.rs:560-565"}
    R1["cursor set to now, schedule.cursor_reset written,<br/>no job<br/>crates/stratum-store/src/schedule.rs:748-759"]
    Q2{"any occurrence after the cursor<br/>and at or before now?<br/>crates/stratum-store/src/schedule.rs:566-568"}
    I0["Idle: nothing written<br/>crates/stratum-store/src/schedule.rs:736"]
    Q3{"a job of the installation<br/>pending or running?<br/>crates/stratum-store/src/schedule.rs:569-571"}
    W0["Waiting: cursor does not move,<br/>the span is considered when the job ends<br/>crates/stratum-store/src/schedule.rs:737"]
    Q4{"policy run_latest, or latest at most<br/>300 s old?<br/>crates/stratum-store/src/schedule.rs:224-225"}
    J1["one job for the latest occurrence, unless that<br/>minute already has one<br/>crates/stratum-store/src/schedule.rs:771-774"]
    J0["no job: the latest counts as passed over,<br/>the cursor still moves<br/>crates/stratum-store/src/schedule.rs:228-234"]
    M1["one schedule.missed: first, last, count to 1000 then more,<br/>reason overlap if a job spanned the first, else downtime<br/>crates/stratum-store/src/schedule.rs:775-791"]
    S0 --> Q1
    Q1 -->|yes| R1
    Q1 -->|no| Q2
    Q2 -->|no| I0
    Q2 -->|yes| Q3
    Q3 -->|yes| W0
    Q3 -->|no| Q4
    Q4 -->|yes| J1
    Q4 -->|no| J0
    J1 --> M1
    J0 --> M1
```

**What it shows.** The cursor is the last occurrence the node considered, or the moment the schedule started from: consent, a schedule change or a resume set it to that moment (`crates/stratum-store/src/installation.rs:1304-1309`, `crates/stratum-store/src/installation.rs:1850`). An occurrence is considered once, when it is after the cursor and at or before now, and considering moves the cursor in the same transaction that makes the job (`crates/stratum-store/src/schedule.rs:13-21`). "Skip" does not stop at the decision: a job made under `skip` that is not claimed within 300 s is recorded `skipped` with outcome `late`, and the claim refuses it in its own transaction (`crates/stratum-store/src/lease.rs:852-854`, `crates/stratum-store/src/schedule.rs:482-498`). A cursor 300 s or less ahead of the clock is left alone and the schedule is idle until the clock catches up (`crates/stratum-store/src/schedule.rs:75-83`). When the owner is resumed after a suspension, the same rule runs once inside the resume transaction with reason `suspended` (`crates/stratum-store/src/schedule.rs:410-473`).

**Why it is this way.** A stepped-forward clock leaves a cursor ahead of the real time, and without the reset the schedule would stall until the clock reached it. After the reset the occurrence that already has a job gets no second one, because the job's key is `(installation, period)` (`crates/stratum-store/src/schedule.rs:75-83`, `crates/stratum-store/src/schedule.rs:694-701`, `crates/stratum-store/src/schema.rs:380`). The host run stopped the controller across three occurrences and found one job, for the latest, and one `schedule.missed` with count 2 on each calendar installation (`docs/evidence/step-4/step-4f-slice-1-host-run.md:22`).

**Invariant:** the passed-over occurrences get no row. They are counted in one record, so a long outage costs one audit record and not thousands (`crates/stratum-store/src/schedule.rs:5-9`).

**Invariant:** `skip` always makes the latest run only if it is at most 300 s old, and exactly 300 s old still runs (`crates/stratum-store/src/schedule.rs:224-225`, `docs/expectations/step-4f.md:78`).

**Open:** the clock half of SJ39, a host clock set back ten minutes, was not run on a host and is checked by automated tests only (`docs/expectations/step-4f.md:119`, `docs/evidence/step-4/step-4f-slice-1-host-run.md:33`).

## FLOW-12.4 Reading five fields in a time zone

```mermaid
flowchart TB
    A["fields and a tz name: the fields are the wall clock of the zone<br/>docs/expectations/step-4f-zones.md:15"]
    B["zone accepted only as UTC or the canonical spelling of a listed name,<br/>at most 64 bytes<br/>crates/stratum-node-core/src/zone.rs:61-78"]
    C["next_after: take the local clock at the instant,<br/>walk local times upward until the instant passes it<br/>crates/stratum-node-core/src/calendar.rs:598-627"]
    D["utc_of: local reading to instant<br/>crates/stratum-node-core/src/zone.rs:107-131"]
    E["one offset: local minus offset<br/>crates/stratum-node-core/src/zone.rs:114-116"]
    F["repeated hour: the earlier instant, the second pass has none<br/>crates/stratum-node-core/src/zone.rs:117-118"]
    G["skipped hour: the instant of the change,<br/>every time in the hour collapses into it<br/>crates/stratum-node-core/src/zone.rs:119-128"]
    H["period is the UTC minute of the instant,<br/>so no two occurrences share a period<br/>crates/stratum-node-core/src/calendar.rs:536-538"]
    L["latest_at_or_before: local ceiling from the clock now<br/>and the last two changes, then walk downward<br/>crates/stratum-node-core/src/zone.rs:136-148"]
    K["floor check at set time: for each clock change until 2100,<br/>compare the pairs p to n and n to n2<br/>crates/stratum-node-core/src/calendar.rs:727-768"]
    A --> B --> C --> D
    D --> E
    D --> F
    D --> G
    E --> H
    F --> H
    G --> H
    C --> L
    B --> K
```

**What it shows.** The rule for a time that does not exist is that it runs once, at the change, so `*/10 2 * * *` has one occurrence the night New York goes forward. The rule for a time that happens twice is that it runs once, at the earlier instant, so `*/30 * * * *` has no occurrence in the second pass of the repeated hour (`docs/expectations/step-4f-zones.md:19-20`). The instant of a local time never falls as the local time rises, which is what lets the search walk local times upward and downward (`crates/stratum-node-core/src/calendar.rs:562-563`). The smallest gap is taken over every clock change from the request until 2100, because a change can bring two occurrences closer than the fields say: `0,58 1,3 * * *` in New York is 120 s apart on one night and 3,480 s on the fields (`docs/expectations/step-4f-zones.md:36`, `crates/stratum-node-core/src/zone.rs:37`). A refusal that is only because of a clock change names the zone and the change (`crates/stratum-store/src/installation.rs:278-288`).

**Why it is this way.** The zone database is bundled in the binary, so a node and its client agree and a container without system zone files behaves as the host does (`docs/expectations/step-4f-zones.md:24`). The scheduler needed no change for zones: the store asks the schedule for occurrences and the period stays the UTC minute (`docs/expectations/step-4f-zones.md:11`). The client keeps a zone unless `--tz` is given, because the wire reads an absent zone as UTC (`crates/stratum-node-cli/src/main.rs:2190-2200`, `docs/expectations/step-4f-zones.md:41`).

**Invariant:** two occurrences never share a UTC minute, including `* * * * *` across both changes (`docs/expectations/step-4f-zones.md:35`, `crates/stratum-node-core/src/calendar.rs:536-538`).

**Invariant:** a schedule is refused when a clock change within the span brings two runs below the floor, and a search that is cheaply refused first never runs it, because the gap search sits last in both store routes (`crates/stratum-store/src/installation.rs:1027-1036`, `crates/stratum-store/src/installation.rs:1833-1841`).

**Tension (floor at set time vs a later database):** the floor is checked once, when a schedule is set, against the database the build carries. A later build with a changed rule can bring two runs of an existing schedule below the floor; schedules are not rechecked, and the one-job-at-a-time rule and the member limits still hold (`docs/expectations/step-4f-zones.md:62`, `crates/stratum-store/src/installation.rs:1840-1841`).

**Tension (repeated hour has no second pass):** in a zone with summer time, `*/30 * * * *` has no run for 90 minutes once a year. The contract states this as the rule, not as an accident (`docs/expectations/step-4f-zones.md:61`).

**Open:** SJ211, a calendar installation in a zone left running across a real clock change, is not run. Two installations are armed for the changes of 2027-03-14 and 2027-04-03, and the node's own preview matched the stated instants, which is a preview and not the case (`docs/expectations/step-4f-zones.md:46`, `docs/evidence/step-4f/alpha19-host-run.md:67`).

**Drift:** the guide's schedule section says the zone contract is "built, not released, not run on a host", while the contract's own header says zones were released in `0.1.0-alpha.19`, and the guide's status paragraph lists zones among slices released in `0.1.0-alpha.18` and `0.1.0-alpha.19` (`docs/scheduled-jobs.md:10`, `docs/scheduled-jobs.md:5`, `docs/expectations/step-4f-zones.md:3`). The client's option documentation for an install still says its calendar is "read in UTC" (`crates/stratum-node-cli/src/app.rs:133`).

## FLOW-12.5 States of an installation's schedule

```mermaid
stateDiagram-v2
    [*] --> PendingConsent: created with cron, zone and policy, cursor unset, crates/stratum-store/src/installation.rs:1042-1063
    PendingConsent --> Active: consent sets the cursor to the activation time, crates/stratum-store/src/installation.rs:1304-1309
    PendingConsent --> Withdrawn: owner withdraws, crates/stratum-store/src/installation.rs:1510
    Active --> Withdrawn: owner withdraws, leases revoked and pending jobs cancelled, crates/stratum-store/src/lease.rs:601-650
    PendingConsent --> Removed: member removed, crates/stratum-store/src/installation.rs:894-931
    Active --> Removed: member removed, crates/stratum-store/src/installation.rs:894-931
    Withdrawn --> [*]
    Removed --> [*]
    state Active {
        [*] --> Scheduling
        Scheduling --> Paused: pause, cursor set to now, revision raised, crates/stratum-store/src/installation.rs:1844
        Paused --> Scheduling: resume starts again from now, crates/stratum-store/src/installation.rs:1845
        Scheduling --> Scheduling: set replaces cron, zone or policy, cursor to now, crates/stratum-store/src/installation.rs:1835-1843
        Scheduling --> Held: owner suspended, key disabled or application disabled, crates/stratum-store/src/schedule.rs:88-92
        Held --> Scheduling: owner resumed, one catch-up, crates/stratum-store/src/schedule.rs:410-473
    }
```

**What it shows.** A calendar installation is its schedule for life: an installation that is manual or on an interval cannot be given one, and a change of schedule on it is `schedule_fixed` (`crates/stratum-store/src/installation.rs:1829-1831`). A `pause` stops the scheduler making jobs, and `run` still works (`crates/stratum-store/src/job.rs:786-793`). Every change raises the revision, sets the cursor to the request's time, and leaves a job already made alone (`crates/stratum-store/src/installation.rs:1847-1864`). Held is not a stored state: the scheduler's query simply leaves the installation out while its owner is suspended, its key is disabled after a restore or its application is disabled (`crates/stratum-store/src/installation.rs:1900-1906`). A suspended owner's resume applies the missed-run rule once, in its own transaction, with reason `suspended`; a restored key's resume starts the cursor from that moment so nothing earlier runs, whatever the policy (`crates/stratum-store/src/schedule.rs:394-409`, `crates/stratum-store/src/installation.rs:1751-1753`). The host run suspended a member across two occurrences and found one job, for the later, on resume and one `schedule.missed` with reason `suspended` (`docs/evidence/step-4/step-4f-slice-1-host-run.md:24`).

**Why it is this way.** An interval installation's periods are numbers the member chose when it was manual, which could collide with minute numbers later, so the contract keeps the kind for life (`docs/expectations/step-4f.md:127`). Changes are limited to ten an hour per installation, counted from the first change of a window, because each change writes an audit record (`crates/stratum-store/src/installation.rs:214-225`, `crates/stratum-store/src/installation.rs:2148-2178`).

**Invariant:** a schedule change by anyone but the owner is the same answer as an installation that does not exist (`crates/stratum-controller/src/api/installations.rs:1289-1292`).

**Invariant:** a paused schedule, a withdrawn or removed installation, and an installation of a disabled application have no further occurrence, while one whose application is merely withdrawn continues (`crates/stratum-store/src/schedule.rs:88-92`, `docs/expectations/step-4f.md:86`).

**Tension (interval keeps making jobs while its key is disabled):** a calendar installation is left out of the scheduler's list while its key is disabled after a restore, but an interval installation is not, and its query checks no key. It makes one pending job that the claim then refuses until the owner resumes, so after the resume a stale job for the old period can run (`crates/stratum-store/src/installation.rs:2036-2050`, `crates/stratum-store/src/schedule.rs:619-658`, `crates/stratum-store/src/job.rs:635`). The code states the difference in a comment and the contract describes the calendar side only (`crates/stratum-store/src/installation.rs:1903-1906`, `docs/expectations/step-4f.md:85`).

## FLOW-12.6 States of a job

```mermaid
stateDiagram-v2
    [*] --> Pending: scheduler, resume or member run makes it, crates/stratum-store/src/job.rs:665-700
    Pending --> Running: claim_lease, lease claimed, crates/stratum-store/src/lease.rs:922-925
    Pending --> Skipped: skip job unclaimed after 300 s, outcome late, crates/stratum-store/src/schedule.rs:674-677
    Pending --> Failed: limit above ceiling, workspace unavailable or secret missing, crates/stratum-store/src/job.rs:1014
    Pending --> Cancelled: withdrawal, suspension or removal, crates/stratum-store/src/lease.rs:649
    Running --> Succeeded: result recorded, crates/stratum-store/src/lease.rs:1106-1108
    Running --> Conflict: result conflict recorded, crates/stratum-store/src/lease.rs:1109-1111
    Running --> Pending: attempt ended, eligible again after 30 s then 120 s, crates/stratum-store/src/lease.rs:723-726
    Running --> Failed: third attempt ended, crates/stratum-store/src/lease.rs:703-706
    Running --> Cancelled: lease revoked, crates/stratum-store/src/lease.rs:649
    Succeeded --> [*]
    Failed --> [*]
    Skipped --> [*]
    Cancelled --> [*]
    Conflict --> [*]
```

**What it shows.** A job stays in progress, and so holds its installation, from the moment it is made until it is `succeeded`, `failed`, `skipped`, `cancelled` or `conflict`: `pending` and `running` are the two states the busy check reads (`crates/stratum-store/src/job.rs:604-614`). A job that failed an attempt and waits for its retry is `pending`, so it still holds the installation and the next scheduled time makes no job behind it (`docs/expectations/step-4f.md:92`). A job gets at most three attempts, with 30 s and then 120 s between them (`crates/stratum-store/src/job.rs:43-50`, `crates/stratum-store/src/job.rs:563-573`). The member's `run` on any kind of installation is refused with `conflict` while a job of it is in progress, and a `run` that names a period that already has a job answers with that job (`crates/stratum-store/src/job.rs:823-828`, `crates/stratum-controller/src/api/installations.rs:319-321`). The skip state is now only for a calendar job that was not claimed in time: the passed-over interval periods that an older store holds as `skipped` rows are counted in a record since this step (`crates/stratum-store/src/job.rs:68-73`).

**Why it is this way.** A run that outlasts its interval would otherwise build an unbounded queue, and on an interval installation the effect is back-to-back runs that miss periods, recorded with reason `overlap` (`docs/scheduled-jobs.md:13`, `docs/scheduled-jobs.md:132`). The member's `run` was brought under the same rule so that nothing queues behind a job in progress (`docs/expectations/step-4f.md:92`).

**Invariant:** at most `MAX_ATTEMPTS` attempts, and a job with no attempts left is never claimed (`crates/stratum-store/src/job.rs:43`, `crates/stratum-store/src/lease.rs:798-800`).

**Invariant:** a `run` in a paused schedule works, and a manual job has no `scheduled_for`, so the `skip` lateness rule never applies to it (`crates/stratum-store/src/job.rs:791-793`, `crates/stratum-store/src/schedule.rs:488-490`).

## FLOW-12.7 Where each bound bites, and in what order

```mermaid
flowchart TB
    subgraph chg["install or schedule change, owner only"]
        C1["replay, existence, owner, state, schedule_fixed<br/>crates/stratum-store/src/installation.rs:1815-1831"]
        C2["install only: pending_consent plus active installations<br/>against limits.installations_per_tenant<br/>crates/stratum-store/src/installation.rs:1020-1026"]
        C3["schedule change only: ten changes an hour<br/>for one installation<br/>crates/stratum-store/src/installation.rs:1833"]
        C4["floor: node limit, manifest minimum, fixed 300 s,<br/>and skip-only manifests, gap search last<br/>crates/stratum-store/src/installation.rs:267-290"]
        C1 --> C2 --> C3 --> C4
    end
    subgraph run["manual run"]
        R1["period named, or the current minute for a calendar<br/>crates/stratum-controller/src/api/installations.rs:1181-1187"]
        R2["a job for that period exists: answer with it<br/>crates/stratum-store/src/job.rs:823-825"]
        R3["else refused if a job is pending or running<br/>crates/stratum-store/src/job.rs:826-828"]
        R1 --> R2 --> R3
    end
    subgraph claimg["claim, in the claim transaction"]
        L1["node cap: runner.max_concurrent_jobs<br/>crates/stratum-store/src/lease.rs:841-844"]
        L2["installation holds no current lease<br/>crates/stratum-store/src/lease.rs:845-847"]
        L3["member cap: runner.max_concurrent_jobs_per_tenant<br/>crates/stratum-store/src/lease.rs:848-851"]
        L4["skip job not older than 300 s<br/>crates/stratum-store/src/lease.rs:852-854"]
        L1 --> L2 --> L3 --> L4
    end
    chg --> run --> claimg
```

**What it shows.** The three limits are public, apply live and are read at each use, with defaults 16, 300 s and 2 (`crates/stratum-node-config/src/schema.rs:794-812`, `docs/scheduled-jobs.md:111-115`). The installation count includes installations waiting for consent and excludes withdrawn and removed ones, and lowering the limit takes nothing away from a member already above it (`crates/stratum-store/src/installation.rs:879-887`, `docs/scheduled-jobs.md:113`). The ordering is the cheapest refusals first, so a request refused cheaply never pays for the clock-change search, which is the dearest check (`crates/stratum-store/src/installation.rs:1829-1841`). In the claim, the pass reads eligible jobs in the order of the member with the fewest current leases first, so one member's second job waits behind every other member's first (`crates/stratum-store/src/job.rs:639-650`, `docs/scheduled-jobs.md:125`). The host record found three members and two slots passing at `0.1.0-alpha.17`, with no sample of 100 where a member held both slots while another waited (`docs/evidence/step-4/step-4f-slice-1-host-run.md:39-41`).

**Why it is this way.** The route's own limit is the gate's request rate per member, which allows millions of changes a day, so the hourly window on one installation is what keeps a member from filling the audit log through the schedule route (`crates/stratum-store/src/installation.rs:217-219`). The interval's own floor is checked against the node and manifest floors too, so `--schedule` cannot walk round them (`docs/expectations/step-4f.md:128`).

**Invariant:** the fixed floor of 300 s holds whatever the node or the manifest says, and an application can raise it only by its manifest (`crates/stratum-store/src/installation.rs:249-252`).

**Invariant:** a refused request writes nothing, and one refused only on the floor is not counted against the hourly window (`docs/expectations/step-4f.md:90`, `docs/expectations/step-4f-zones.md:73`).

**Debt:** at the defaults one member can impose 16 installations every 300 s, 4,608 runs a day with four or five audit records each. The guide says this is arithmetic, and that whether a real node bears it has not been measured (`docs/scheduled-jobs.md:153`).

**Drift:** the zone contract says a schedule refused on the floor "is still not counted against the member's hourly change limit", but the limit is counted per installation, as the schedule contract and the code have it (`docs/expectations/step-4f-zones.md:73`, `docs/expectations/step-4f.md:103`, `crates/stratum-store/src/installation.rs:2148-2178`).

**Open:** the guide says a full node shows as jobs that stay `pending` and, under `skip`, become `skipped` with outcome `late`; "how a real node behaves at the defaults has not been run" (`docs/scheduled-jobs.md:127`).

## FLOW-12.8 Trust boundary, who can make a job run and when

```mermaid
flowchart TB
    subgraph mem["member, one signed key"]
        M1["owner of an installation: sets cron, zone, policy,<br/>pauses, resumes, runs by hand<br/>crates/stratum-controller/src/api/installations.rs:1264-1301"]
    end
    subgraph gate["gate"]
        G1["tenant routes take a path of lower-case segments,<br/>never on the proxy listener<br/>crates/stratum-gate/src/handler.rs:315"]
    end
    subgraph ctlz["controller, the only clock and the only scheduler"]
        C1["owner lock, then the writer lock,<br/>a change by another member answers not found<br/>crates/stratum-controller/src/api/installations.rs:1267-1292"]
        C2["scheduler acts as the system, never as a member<br/>crates/stratum-store/src/schedule.rs:331-335"]
    end
    subgraph adm["administrator and author, bounds only"]
        A1["three limits in stratum.toml, applied live<br/>crates/stratum-node-config/src/schema.rs:794-812"]
        A2["manifest floor and skip-only, read at each request<br/>crates/stratum-controller/src/api/installations.rs:575-584"]
    end
    subgraph job["job container"]
        J1["reads its period and bounds from its environment,<br/>no way to schedule itself<br/>crates/stratum-controller/src/work/scheduler.rs:445-468"]
    end
    X["root on the host reads and writes every schedule<br/>docs/design/ADR.md:24"]
    M1 --> G1 --> C1 --> C2 --> J1
    A1 --> C1
    A2 --> C1
    X -. can alter .-> C2
```

**What it shows.** Only the installation's owner can set, pause, resume or run it, and the controller verifies the signed request again after the gate, against its own origin (`crates/stratum-gate/src/handler.rs:1096-1115`, `crates/stratum-controller/src/api/installations.rs:1264-1292`). The scheduler writes as `Actor::System` and a member has no route that makes a scheduled job on its behalf (`crates/stratum-store/src/schedule.rs:331-335`). The administrator and the author can only bound the schedule: the node's floor and member limits, and the manifest's minimum gap and skip-only rule, each read when the request arrives (`crates/stratum-controller/src/api/installations.rs:575-584`). The application's own job cannot schedule itself: scheduled work is a job, never a workspace daemon (`docs/design/ADR.md:70`). What a job is given beyond its period, its secrets and egress, is FLOW-13.

**Why it is this way.** The operator has root on the host and the audit trail is tamper-evident, not confidential against them (`docs/design/ADR.md:24`). The schedule's honesty therefore rests on the controller's clock and the store, and on the audit records every transition writes, not on a hidden party (`crates/stratum-store/src/schedule.rs:287`).

**Invariant:** the gate's tenant route check is exact and never a lexical prefix, so `/api/v1/installationsX`, a trailing slash or a query is not a tenant route (`crates/stratum-gate/src/handler.rs:309-313`).

**Invariant:** the names `installation.schedule_changed`, `schedule.missed` and `schedule.cursor_reset` are reserved: they cannot be written through the general audit append (`docs/expectations/step-4f.md:90`).

**Tension (one clock, no external time source):** the cursor and every occurrence rest on the controller's wall clock. A clock stepped back by up to 300 s idles the schedule, and one stepped ahead by more makes the node write `schedule.cursor_reset`; a run made while the clock was ahead is not made again when that time really comes (`docs/scheduled-jobs.md:139`, `crates/stratum-store/src/schedule.rs:75-83`).
