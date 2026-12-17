------------------------- MODULE ParallelScheduler -------------------------
(***************************************************************************)
(* The bulk replacement of parallel_scheduler and its backend              *)
(* ([exec.par.scheduler], [exec.parschedrepl]).                            *)
(*                                                                         *)
(* parallel-scheduler-domain replaces bulk_chunked with a sender that,     *)
(* once its child has completed with values, calls                         *)
(* b.schedule_bulk_chunked(n, r, s). r is a proxy for the receiver, and s  *)
(* is storage the backend may use. The backend calls r.execute(b, e) on    *)
(* its own threads and then exactly one of r.set_value(), r.set_error(e)   *)
(* and r.set_stopped().                                                    *)
(*                                                                         *)
(* The model has one such operation with N chunks, one chunk per call to   *)
(* execute, and a backend that does anything [exec.parschedrepl.psb]       *)
(* allows:                                                                 *)
(*                                                                         *)
(*   - a chunk is executed at most once;                                   *)
(*   - set_value is called only if every chunk was executed;               *)
(*   - set_error and set_stopped may be called at any time;                *)
(*   - every call to execute happens before the completion call.           *)
(*                                                                         *)
(* The operation state holds the values of the child (which execute        *)
(* passes to f), the proxy and the storage. The receiver destroys it when  *)
(* it is completed, as the Preconditions of schedule_bulk_chunked allow:   *)
(* the proxy, the storage and the backend need only last until the         *)
(* completion call begins. The backend keeps its record of the chunks in   *)
(* the storage.                                                            *)
(*                                                                         *)
(* The threads are the backend's workers. Each takes chunks, executes      *)
(* them, and may make the completion call.                                 *)
(*                                                                         *)
(*   Throws       f may throw.                                             *)
(*   Capture      What execute does with an exception from f.              *)
(*                FALSE: the draft. execute is noexcept and its effects    *)
(*                are those of f(b, e, args...), so the exception leaves   *)
(*                a noexcept function.                                     *)
(*                TRUE: as stdexec does. execute catches it and keeps the  *)
(*                first one, with an atomic flag to decide which is        *)
(*                first, and set_value turns into set_error with it.       *)
(*   Unordered    A mutation: the backend does not order the calls to      *)
(*                execute before the completion call.                      *)
(*   DropLastRef  The receiver, when it is completed, drops the last       *)
(*                reference to the backend. Its destructor waits for the   *)
(*                other workers, and the worker that made the completion   *)
(*                call then returns into the backend.                      *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, N, Throws, Capture, Unordered, DropLastRef

ASSUME
  /\ N \in Nat /\ N > 0
  /\ Throws \in BOOLEAN /\ Capture \in BOOLEAN
  /\ Unordered \in BOOLEAN /\ DropLastRef \in BOOLEAN

Chunks == 1..N

(*--algorithm ParallelScheduler {
  variables
    \* The backend's record of the chunks. It is in the storage s.
    chunk = [i \in Chunks |-> "todo"],
    \* The completion call on the proxy has begun.
    called = FALSE,
    \* The operation state: the child's values, the proxy and the storage.
    opAlive = TRUE,
    \* The backend object.
    backendAlive = TRUE,
    \* The proxy's record of an exception from f (Capture).
    hasExc = FALSE,          \* atomic
    exc = 0,                 \* the chunk whose exception is kept, or 0
    writing = FALSE,         \* a write to exc is in progress
    \* History.
    executed = [i \in Chunks |-> 0],
    threw = {},
    completions = 0,
    result = "none",
    terminated = FALSE,
    bad = {};

  define {
    BackendUse == IF backendAlive THEN {} ELSE {"backend"}
    StorageUse == IF opAlive THEN {} ELSE {"storage"}
    OpUse == IF opAlive THEN {} ELSE {"op"}

    \* Nothing is used after it is destroyed, and exc is not read while it
    \* is written.
    NoUseAfterDestroy == bad = {}
    \* The receiver is completed at most once.
    AtMostOnce == completions <= 1
    \* No exception leaves a noexcept function.
    NoTerminate == ~terminated
    \* f is called at most once for each chunk.
    ExecutedAtMostOnce == \A i \in Chunks : executed[i] <= 1
    \* A value completion means that f was called for every chunk and did
    \* not throw.
    ValueMeansAll ==
      result = "value" => (\A i \in Chunks : executed[i] = 1) /\ threw = {}
    \* The receiver is completed.
    Finishes == <>(completions = 1)
  }

  fair process (worker \in Workers)
    variables item = 0, kind = "none", old = FALSE;
  {
  w_take:
    either {
      \* Take a chunk.
      await Unordered \/ ~called;
      with (i \in {j \in Chunks : chunk[j] = "todo"}) {
        chunk[i] := "running";
        item := i;
      };
      bad := bad \cup BackendUse \cup StorageUse;
      goto w_exec;
    } or {
      \* Make the completion call.
      await ~called;
      await Unordered \/ \A j \in Chunks : chunk[j] # "running";
      with (k \in {"value", "error", "stopped"}) {
        await k = "value" => \A j \in Chunks : chunk[j] = "done";
        kind := k;
      };
      called := TRUE;
      bad := bad \cup BackendUse \cup StorageUse;
      goto w_call;
    } or {
      \* The operation is finished: nothing left to do.
      await called;
      bad := bad \cup BackendUse;
      goto Done;
    };

  \* r.execute(item, item + 1): f(item, item + 1, args...).
  w_exec:
    bad := bad \cup OpUse;
    executed[item] := executed[item] + 1;
    if (Throws) {
      either { goto w_done }
      or { threw := threw \cup {item}; goto w_throw }
    } else {
      goto w_done;
    };
  w_throw:
    if (~Capture) {
      terminated := TRUE;
      goto Done;
    } else {
      \* has_exception.exchange(true)
      old := hasExc;
      hasExc := TRUE;
      bad := bad \cup OpUse;
    };
  w_store:
    if (old) {
      goto w_done;
    } else {
      writing := TRUE;
      bad := bad \cup OpUse;
    };
  w_store2:
    exc := item;
    writing := FALSE;

  \* execute has returned. The backend records it.
  w_done:
    bad := bad \cup StorageUse;
    chunk[item] := "done";
    goto w_take;

  \* r.set_value(), r.set_error(e) or r.set_stopped(). The receiver is
  \* completed, and destroys the operation state.
  w_call:
    bad := bad \cup OpUse
      \cup (IF kind = "value" /\ Capture /\ writing THEN {"race"} ELSE {});
    if (kind = "value" /\ Capture /\ exc # 0) {
      result := "error";
    } else {
      result := kind;
    };
    completions := completions + 1;
    opAlive := FALSE;
  \* The receiver may drop the last reference to the backend.
  w_dtor:
    if (DropLastRef) {
      await \A v \in Workers \ {self} : pc[v] = "Done";
      backendAlive := FALSE;
    };
  \* The completion call returns into the backend.
  w_ret:
    bad := bad \cup BackendUse;
  }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "dca8dca9" /\ chksum(tla) = "effe5261")
VARIABLES pc, chunk, called, opAlive, backendAlive, hasExc, exc, writing, 
          executed, threw, completions, result, terminated, bad

(* define statement *)
BackendUse == IF backendAlive THEN {} ELSE {"backend"}
StorageUse == IF opAlive THEN {} ELSE {"storage"}
OpUse == IF opAlive THEN {} ELSE {"op"}



NoUseAfterDestroy == bad = {}

AtMostOnce == completions <= 1

NoTerminate == ~terminated

ExecutedAtMostOnce == \A i \in Chunks : executed[i] <= 1


ValueMeansAll ==
  result = "value" => (\A i \in Chunks : executed[i] = 1) /\ threw = {}

Finishes == <>(completions = 1)

VARIABLES item, kind, old

vars == << pc, chunk, called, opAlive, backendAlive, hasExc, exc, writing, 
           executed, threw, completions, result, terminated, bad, item, kind, 
           old >>

ProcSet == (Workers)

Init == (* Global variables *)
        /\ chunk = [i \in Chunks |-> "todo"]
        /\ called = FALSE
        /\ opAlive = TRUE
        /\ backendAlive = TRUE
        /\ hasExc = FALSE
        /\ exc = 0
        /\ writing = FALSE
        /\ executed = [i \in Chunks |-> 0]
        /\ threw = {}
        /\ completions = 0
        /\ result = "none"
        /\ terminated = FALSE
        /\ bad = {}
        (* Process worker *)
        /\ item = [self \in Workers |-> 0]
        /\ kind = [self \in Workers |-> "none"]
        /\ old = [self \in Workers |-> FALSE]
        /\ pc = [self \in ProcSet |-> "w_take"]

w_take(self) == /\ pc[self] = "w_take"
                /\ \/ /\ Unordered \/ ~called
                      /\ \E i \in {j \in Chunks : chunk[j] = "todo"}:
                           /\ chunk' = [chunk EXCEPT ![i] = "running"]
                           /\ item' = [item EXCEPT ![self] = i]
                      /\ bad' = (bad \cup BackendUse \cup StorageUse)
                      /\ pc' = [pc EXCEPT ![self] = "w_exec"]
                      /\ UNCHANGED <<called, kind>>
                   \/ /\ ~called
                      /\ Unordered \/ \A j \in Chunks : chunk[j] # "running"
                      /\ \E k \in {"value", "error", "stopped"}:
                           /\ k = "value" => \A j \in Chunks : chunk[j] = "done"
                           /\ kind' = [kind EXCEPT ![self] = k]
                      /\ called' = TRUE
                      /\ bad' = (bad \cup BackendUse \cup StorageUse)
                      /\ pc' = [pc EXCEPT ![self] = "w_call"]
                      /\ UNCHANGED <<chunk, item>>
                   \/ /\ called
                      /\ bad' = (bad \cup BackendUse)
                      /\ pc' = [pc EXCEPT ![self] = "Done"]
                      /\ UNCHANGED <<chunk, called, item, kind>>
                /\ UNCHANGED << opAlive, backendAlive, hasExc, exc, writing, 
                                executed, threw, completions, result, 
                                terminated, old >>

w_exec(self) == /\ pc[self] = "w_exec"
                /\ bad' = (bad \cup OpUse)
                /\ executed' = [executed EXCEPT ![item[self]] = executed[item[self]] + 1]
                /\ IF Throws
                      THEN /\ \/ /\ pc' = [pc EXCEPT ![self] = "w_done"]
                                 /\ threw' = threw
                              \/ /\ threw' = (threw \cup {item[self]})
                                 /\ pc' = [pc EXCEPT ![self] = "w_throw"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "w_done"]
                           /\ threw' = threw
                /\ UNCHANGED << chunk, called, opAlive, backendAlive, hasExc, 
                                exc, writing, completions, result, terminated, 
                                item, kind, old >>

w_throw(self) == /\ pc[self] = "w_throw"
                 /\ IF ~Capture
                       THEN /\ terminated' = TRUE
                            /\ pc' = [pc EXCEPT ![self] = "Done"]
                            /\ UNCHANGED << hasExc, bad, old >>
                       ELSE /\ old' = [old EXCEPT ![self] = hasExc]
                            /\ hasExc' = TRUE
                            /\ bad' = (bad \cup OpUse)
                            /\ pc' = [pc EXCEPT ![self] = "w_store"]
                            /\ UNCHANGED terminated
                 /\ UNCHANGED << chunk, called, opAlive, backendAlive, exc, 
                                 writing, executed, threw, completions, result, 
                                 item, kind >>

w_store(self) == /\ pc[self] = "w_store"
                 /\ IF old[self]
                       THEN /\ pc' = [pc EXCEPT ![self] = "w_done"]
                            /\ UNCHANGED << writing, bad >>
                       ELSE /\ writing' = TRUE
                            /\ bad' = (bad \cup OpUse)
                            /\ pc' = [pc EXCEPT ![self] = "w_store2"]
                 /\ UNCHANGED << chunk, called, opAlive, backendAlive, hasExc, 
                                 exc, executed, threw, completions, result, 
                                 terminated, item, kind, old >>

w_store2(self) == /\ pc[self] = "w_store2"
                  /\ exc' = item[self]
                  /\ writing' = FALSE
                  /\ pc' = [pc EXCEPT ![self] = "w_done"]
                  /\ UNCHANGED << chunk, called, opAlive, backendAlive, hasExc, 
                                  executed, threw, completions, result, 
                                  terminated, bad, item, kind, old >>

w_done(self) == /\ pc[self] = "w_done"
                /\ bad' = (bad \cup StorageUse)
                /\ chunk' = [chunk EXCEPT ![item[self]] = "done"]
                /\ pc' = [pc EXCEPT ![self] = "w_take"]
                /\ UNCHANGED << called, opAlive, backendAlive, hasExc, exc, 
                                writing, executed, threw, completions, result, 
                                terminated, item, kind, old >>

w_call(self) == /\ pc[self] = "w_call"
                /\ bad' = (     bad \cup OpUse
                           \cup (IF kind[self] = "value" /\ Capture /\ writing THEN {"race"} ELSE {}))
                /\ IF kind[self] = "value" /\ Capture /\ exc # 0
                      THEN /\ result' = "error"
                      ELSE /\ result' = kind[self]
                /\ completions' = completions + 1
                /\ opAlive' = FALSE
                /\ pc' = [pc EXCEPT ![self] = "w_dtor"]
                /\ UNCHANGED << chunk, called, backendAlive, hasExc, exc, 
                                writing, executed, threw, terminated, item, 
                                kind, old >>

w_dtor(self) == /\ pc[self] = "w_dtor"
                /\ IF DropLastRef
                      THEN /\ \A v \in Workers \ {self} : pc[v] = "Done"
                           /\ backendAlive' = FALSE
                      ELSE /\ TRUE
                           /\ UNCHANGED backendAlive
                /\ pc' = [pc EXCEPT ![self] = "w_ret"]
                /\ UNCHANGED << chunk, called, opAlive, hasExc, exc, writing, 
                                executed, threw, completions, result, 
                                terminated, bad, item, kind, old >>

w_ret(self) == /\ pc[self] = "w_ret"
               /\ bad' = (bad \cup BackendUse)
               /\ pc' = [pc EXCEPT ![self] = "Done"]
               /\ UNCHANGED << chunk, called, opAlive, backendAlive, hasExc, 
                               exc, writing, executed, threw, completions, 
                               result, terminated, item, kind, old >>

worker(self) == w_take(self) \/ w_exec(self) \/ w_throw(self)
                   \/ w_store(self) \/ w_store2(self) \/ w_done(self)
                   \/ w_call(self) \/ w_dtor(self) \/ w_ret(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in Workers: worker(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in Workers : WF_vars(worker(self))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
=============================================================================
