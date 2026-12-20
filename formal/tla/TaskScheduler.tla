---------------------------- MODULE TaskScheduler ----------------------------
(***************************************************************************)
(* The operation state that task_scheduler's backend creates                *)
(* ([exec.task.scheduler]/8-12).                                           *)
(*                                                                         *)
(* task_scheduler reaches the scheduler it wraps through backend-for,      *)
(* which implements the parallel-scheduler backend interface               *)
(* ([exec.parschedrepl.psb]). Its schedule(r, s) "constructs an operation  *)
(* state os with connect(schedule(sched_), WRAP-RCVR(r)) and calls         *)
(* start(os)". The draft does not say where os lives or when it is         *)
(* destroyed. This model has a constant for each choice:                   *)
(*                                                                         *)
(*   OsIn     "local"    a variable of schedule(r, s), destroyed when      *)
(*                       that function returns;                            *)
(*            "storage"  the preallocated backend storage s;               *)
(*            "heap"     an allocation of its own.                         *)
(*   Destroy  when WRAP-RCVR(r) destroys os, for the last two: "never",    *)
(*            "before" it calls the completion function of r, or "after".  *)
(*   MayInline, MayQueue   the wrapped scheduler may complete inside       *)
(*            start (as inline_scheduler does), or on another thread.      *)
(*                                                                         *)
(* What the interface promises: r and s are valid until a completion       *)
(* function of r is called. That call completes the receiver of the        *)
(* task_scheduler's own operation, which may then be destroyed, with the   *)
(* proxy and the storage in it.                                            *)
(*                                                                         *)
(* An operation state must stay alive until its operation completes, and   *)
(* may be destroyed from inside the completion call. start does not use it *)
(* after it has handed the work off.                                       *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Caller   starts the task_scheduler's operation, which calls           *)
(*            schedule(r, s) on the backend.                               *)
(*   Worker   the wrapped scheduler's resource. It runs the operation and  *)
(*            completes it.                                                *)
(*   Env      destroys the task_scheduler's operation once its receiver    *)
(*            has been completed.                                          *)
(***************************************************************************)
EXTENDS Naturals, Sequences, TLC

CONSTANTS OsIn, Destroy, MayInline, MayQueue

ASSUME /\ OsIn \in {"local", "storage", "heap"}
       /\ Destroy \in {"never", "before", "after"}
       /\ MayInline \in BOOLEAN
       /\ MayQueue \in BOOLEAN
       /\ MayInline \/ MayQueue

(* --algorithm TaskScheduler {
  variables
    os = "none",          \* "none", "alive" or "destroyed"
    storageValid = TRUE,  \* the preallocated storage s
    frontAlive = TRUE,    \* the task_scheduler's operation, with the proxy r
    queued = FALSE,       \* the work is with the worker
    completions = 0,      \* calls of a completion function of r
    bad = {};             \* what was used after it was destroyed

  define {
    \* os can be used: it is alive, and so is the memory it is in.
    OsOk == os = "alive" /\ (OsIn = "storage" => storageValid)
  }

  macro Use(ok, what) {
    if (~(ok)) { bad := bad \cup {what} };
  }

  \* A completion function of WRAP-RCVR(r), called by the operation os.
  procedure Finish() {
    f1: if (Destroy = "before" /\ OsIn # "local") {
          Use(OsOk, "os");
          os := "destroyed";
        };
    f2: \* The completion function of r. The storage is no longer valid.
        Use(frontAlive, "proxy");
        storageValid := FALSE;
        completions := completions + 1;
    f3: if (Destroy = "after" /\ OsIn # "local") {
          Use(OsOk, IF os = "alive" THEN "storage" ELSE "os");
          os := "destroyed";
        };
    f4: return;
  }

  \* backend-for::schedule(r, s)
  fair process (caller = "caller") {
    c1: \* Construct os.
        Use(OsIn = "storage" => storageValid, "storage");
        os := "alive";
    c2: \* start(os)
        Use(OsOk, "os");
        either {
          await MayInline;
          call Finish();
        } or {
          await MayQueue;
          queued := TRUE;
        };
    c3: \* schedule returns. A local os is destroyed, completed or not.
        if (OsIn = "local") {
          Use(completions > 0, "os");
          os := "destroyed";
        };
  }

  \* The wrapped scheduler's resource runs the operation.
  fair process (worker = "worker") {
    w1: await queued \/ completions > 0;
        if (queued) {
          Use(OsOk, "os");
          call Finish();
        };
    w2: skip;
  }

  \* The receiver's side destroys the task_scheduler's operation.
  fair process (env = "env") {
    e1: await completions > 0;
        frontAlive := FALSE;
  }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "3f55e602" /\ chksum(tla) = "e719d477")
VARIABLES pc, os, storageValid, frontAlive, queued, completions, bad, stack

(* define statement *)
OsOk == os = "alive" /\ (OsIn = "storage" => storageValid)


vars == << pc, os, storageValid, frontAlive, queued, completions, bad, stack
        >>

ProcSet == {"caller"} \cup {"worker"} \cup {"env"}

Init == (* Global variables *)
        /\ os = "none"
        /\ storageValid = TRUE
        /\ frontAlive = TRUE
        /\ queued = FALSE
        /\ completions = 0
        /\ bad = {}
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = "caller" -> "c1"
                                        [] self = "worker" -> "w1"
                                        [] self = "env" -> "e1"]

f1(self) == /\ pc[self] = "f1"
            /\ IF Destroy = "before" /\ OsIn # "local"
                  THEN /\ IF ~(OsOk)
                             THEN /\ bad' = (bad \cup {"os"})
                             ELSE /\ TRUE
                                  /\ bad' = bad
                       /\ os' = "destroyed"
                  ELSE /\ TRUE
                       /\ UNCHANGED << os, bad >>
            /\ pc' = [pc EXCEPT ![self] = "f2"]
            /\ UNCHANGED << storageValid, frontAlive, queued, completions, 
                            stack >>

f2(self) == /\ pc[self] = "f2"
            /\ IF ~(frontAlive)
                  THEN /\ bad' = (bad \cup {"proxy"})
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ storageValid' = FALSE
            /\ completions' = completions + 1
            /\ pc' = [pc EXCEPT ![self] = "f3"]
            /\ UNCHANGED << os, frontAlive, queued, stack >>

f3(self) == /\ pc[self] = "f3"
            /\ IF Destroy = "after" /\ OsIn # "local"
                  THEN /\ IF ~(OsOk)
                             THEN /\ bad' = (bad \cup {(IF os = "alive" THEN "storage" ELSE "os")})
                             ELSE /\ TRUE
                                  /\ bad' = bad
                       /\ os' = "destroyed"
                  ELSE /\ TRUE
                       /\ UNCHANGED << os, bad >>
            /\ pc' = [pc EXCEPT ![self] = "f4"]
            /\ UNCHANGED << storageValid, frontAlive, queued, completions, 
                            stack >>

f4(self) == /\ pc[self] = "f4"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << os, storageValid, frontAlive, queued, completions, 
                            bad >>

Finish(self) == f1(self) \/ f2(self) \/ f3(self) \/ f4(self)

c1 == /\ pc["caller"] = "c1"
      /\ IF ~((OsIn = "storage" => storageValid))
            THEN /\ bad' = (bad \cup {"storage"})
            ELSE /\ TRUE
                 /\ bad' = bad
      /\ os' = "alive"
      /\ pc' = [pc EXCEPT !["caller"] = "c2"]
      /\ UNCHANGED << storageValid, frontAlive, queued, completions, stack >>

c2 == /\ pc["caller"] = "c2"
      /\ IF ~(OsOk)
            THEN /\ bad' = (bad \cup {"os"})
            ELSE /\ TRUE
                 /\ bad' = bad
      /\ \/ /\ MayInline
            /\ stack' = [stack EXCEPT !["caller"] = << [ procedure |->  "Finish",
                                                         pc        |->  "c3" ] >>
                                                     \o stack["caller"]]
            /\ pc' = [pc EXCEPT !["caller"] = "f1"]
            /\ UNCHANGED queued
         \/ /\ MayQueue
            /\ queued' = TRUE
            /\ pc' = [pc EXCEPT !["caller"] = "c3"]
            /\ stack' = stack
      /\ UNCHANGED << os, storageValid, frontAlive, completions >>

c3 == /\ pc["caller"] = "c3"
      /\ IF OsIn = "local"
            THEN /\ IF ~((completions > 0))
                       THEN /\ bad' = (bad \cup {"os"})
                       ELSE /\ TRUE
                            /\ bad' = bad
                 /\ os' = "destroyed"
            ELSE /\ TRUE
                 /\ UNCHANGED << os, bad >>
      /\ pc' = [pc EXCEPT !["caller"] = "Done"]
      /\ UNCHANGED << storageValid, frontAlive, queued, completions, stack >>

caller == c1 \/ c2 \/ c3

w1 == /\ pc["worker"] = "w1"
      /\ queued \/ completions > 0
      /\ IF queued
            THEN /\ IF ~(OsOk)
                       THEN /\ bad' = (bad \cup {"os"})
                       ELSE /\ TRUE
                            /\ bad' = bad
                 /\ stack' = [stack EXCEPT !["worker"] = << [ procedure |->  "Finish",
                                                              pc        |->  "w2" ] >>
                                                          \o stack["worker"]]
                 /\ pc' = [pc EXCEPT !["worker"] = "f1"]
            ELSE /\ pc' = [pc EXCEPT !["worker"] = "w2"]
                 /\ UNCHANGED << bad, stack >>
      /\ UNCHANGED << os, storageValid, frontAlive, queued, completions >>

w2 == /\ pc["worker"] = "w2"
      /\ TRUE
      /\ pc' = [pc EXCEPT !["worker"] = "Done"]
      /\ UNCHANGED << os, storageValid, frontAlive, queued, completions, bad, 
                      stack >>

worker == w1 \/ w2

e1 == /\ pc["env"] = "e1"
      /\ completions > 0
      /\ frontAlive' = FALSE
      /\ pc' = [pc EXCEPT !["env"] = "Done"]
      /\ UNCHANGED << os, storageValid, queued, completions, bad, stack >>

env == e1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == caller \/ worker \/ env
           \/ (\E self \in ProcSet: Finish(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(caller) /\ WF_vars(Finish("caller"))
        /\ WF_vars(worker) /\ WF_vars(Finish("worker"))
        /\ WF_vars(env)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

\* Nothing is used after it is destroyed.
NoUseAfterDestroy == bad = {}

\* The proxy is completed at most once.
AtMostOnce == completions <= 1

\* The proxy is completed.
Finishes == <>(completions = 1)

\* The destructor of os runs.
OsDestroyed == <>(os = "destroyed")
=============================================================================
