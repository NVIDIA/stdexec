------------------------------ MODULE RunLoop ------------------------------
(***************************************************************************)
(* run_loop ([exec.run.loop]).                                             *)
(*                                                                         *)
(* A run_loop has a first-in-first-out queue of work and a state:          *)
(* starting, running, finishing or finished. run() executes work on the    *)
(* calling thread until the queue is empty and finish() has been called.   *)
(*                                                                         *)
(* The draft says pop-front, push-back and finish execute atomically, so   *)
(* each is one step here. It does not say that of the first thing run()    *)
(* does: "if the state is starting, sets the state to running".            *)
(* AtomicRunStart chooses whether that is one step or two.                 *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Runner    calls run(), and destroys the run_loop when run() returns.  *)
(*   Ops       each may start one schedule operation, which is             *)
(*             push-back. execute() then completes it on the runner.       *)
(*   Finisher  calls finish().                                             *)
(*                                                                         *)
(* finish() is called exactly once: by the Finisher thread at any time,    *)
(* or on the runner by the completion of one of the operations. The        *)
(* variable finisher says which. This is how sync_wait uses a run_loop:    *)
(* its receiver calls finish() on whatever thread the work completes.      *)
(*                                                                         *)
(* Constants:                                                              *)
(*                                                                         *)
(*   AtomicRunStart     run() tests and sets the state in one step.        *)
(*   LatePush           operations may be started after finish() has been  *)
(*                      called, for as long as the run_loop exists.        *)
(*   TouchAfterPublish  push-back and finish use the run_loop once more    *)
(*                      after their effect is visible, for example to      *)
(*                      wake the runner. A mutation.                       *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  Ops, Runner, Finisher, None,
  AtomicRunStart, LatePush, TouchAfterPublish

ASSUME
  /\ {AtomicRunStart, LatePush, TouchAfterPublish} \subseteq BOOLEAN
  /\ Cardinality(Ops \cup {Runner, Finisher, None}) = Cardinality(Ops) + 3

(*--algorithm RunLoop {
  variables
    \* The run_loop. Its count is the length of the queue.
    alive = TRUE,
    state = "starting",
    queue = << >>,

    \* Who calls finish(): the Finisher thread, or the completion of one of
    \* the operations.
    finisher \in Ops \cup {Finisher},

    \* The operations: "idle", "queued", "executed".
    opst = [o \in Ops |-> "idle"],
    done = [o \in Ops |-> 0],      \* completions of each operation

    \* History.
    pushed = << >>,                \* the operations, in the order pushed
    executed = << >>,              \* ... and in the order executed
    finishCalled = FALSE,
    runReturned = FALSE,
    badExpects = FALSE,            \* run() or finish() was called in a
                                   \* state its precondition excludes
    terminated = FALSE,            \* the destructor called terminate
    uaf = FALSE;                   \* the run_loop was used after it was
                                   \* destroyed

  macro Touch() {
    if (~alive) { uaf := TRUE };
  }

  \* finish()
  macro Finish() {
    Touch();
    badExpects := badExpects \/ state \notin {"starting", "running"};
    state := "finishing";
    finishCalled := TRUE;
  }

  fair process (runner = Runner)
    variables seen = "none", cur = None;
  {
    \* run()
    r1: badExpects := badExpects \/ state \notin {"starting", "finishing"};
        if (AtomicRunStart) {
          state := IF state = "starting" THEN "running" ELSE state;
        } else {
          seen := state;
        };
    r2: if (~AtomicRunStart /\ seen = "starting") {
          state := "running";
        };
    r3: \* pop-front
        await Len(queue) > 0 \/ state = "finishing";
        if (Len(queue) > 0) {
          cur := Head(queue);
          queue := Tail(queue);
        } else {
          state := "finished";
          cur := None;
        };
    r4: if (cur = None) {
          goto r6;
        } else {
          \* execute(): complete the operation.
          done[cur] := done[cur] + 1;
          opst[cur] := "executed";
          executed := Append(executed, cur);
        };
    r5: if (finisher = cur) {
          Finish();
        };
        goto r3;
    r6: runReturned := TRUE;
    r7: \* ~run_loop()
        terminated := Len(queue) # 0 \/ state = "running";
        alive := FALSE;
  }

  fair process (op \in Ops) {
    o1: either {
          \* start(): push-back
          await alive /\ (LatePush \/ ~finishCalled);
          Touch();
          queue := Append(queue, self);
          pushed := Append(pushed, self);
          opst[self] := "queued";
        } or {
          \* The operation whose completion calls finish() is always
          \* started. The others need not be.
          await self # finisher;
        };
    o2: if (TouchAfterPublish /\ opst[self] # "idle") {
          Touch();
        };
  }

  fair process (fin = Finisher) {
    f1: await finisher = Finisher;
        Finish();
    f2: if (TouchAfterPublish) {
          Touch();
        };
  }
} *)
\* BEGIN TRANSLATION
VARIABLES pc, alive, state, queue, finisher, opst, done, pushed, executed, 
          finishCalled, runReturned, badExpects, terminated, uaf, seen, cur

vars == << pc, alive, state, queue, finisher, opst, done, pushed, executed, 
           finishCalled, runReturned, badExpects, terminated, uaf, seen, cur
        >>

ProcSet == {Runner} \cup (Ops) \cup {Finisher}

Init == (* Global variables *)
        /\ alive = TRUE
        /\ state = "starting"
        /\ queue = << >>
        /\ finisher \in (Ops \cup {Finisher})
        /\ opst = [o \in Ops |-> "idle"]
        /\ done = [o \in Ops |-> 0]
        /\ pushed = << >>
        /\ executed = << >>
        /\ finishCalled = FALSE
        /\ runReturned = FALSE
        /\ badExpects = FALSE
        /\ terminated = FALSE
        /\ uaf = FALSE
        (* Process runner *)
        /\ seen = "none"
        /\ cur = None
        /\ pc = [self \in ProcSet |-> CASE self = Runner -> "r1"
                                        [] self \in Ops -> "o1"
                                        [] self = Finisher -> "f1"]

r1 == /\ pc[Runner] = "r1"
      /\ badExpects' = (badExpects \/ state \notin {"starting", "finishing"})
      /\ IF AtomicRunStart
            THEN /\ state' = (IF state = "starting" THEN "running" ELSE state)
                 /\ seen' = seen
            ELSE /\ seen' = state
                 /\ state' = state
      /\ pc' = [pc EXCEPT ![Runner] = "r2"]
      /\ UNCHANGED << alive, queue, finisher, opst, done, pushed, executed, 
                      finishCalled, runReturned, terminated, uaf, cur >>

r2 == /\ pc[Runner] = "r2"
      /\ IF ~AtomicRunStart /\ seen = "starting"
            THEN /\ state' = "running"
            ELSE /\ TRUE
                 /\ state' = state
      /\ pc' = [pc EXCEPT ![Runner] = "r3"]
      /\ UNCHANGED << alive, queue, finisher, opst, done, pushed, executed, 
                      finishCalled, runReturned, badExpects, terminated, uaf, 
                      seen, cur >>

r3 == /\ pc[Runner] = "r3"
      /\ Len(queue) > 0 \/ state = "finishing"
      /\ IF Len(queue) > 0
            THEN /\ cur' = Head(queue)
                 /\ queue' = Tail(queue)
                 /\ state' = state
            ELSE /\ state' = "finished"
                 /\ cur' = None
                 /\ queue' = queue
      /\ pc' = [pc EXCEPT ![Runner] = "r4"]
      /\ UNCHANGED << alive, finisher, opst, done, pushed, executed, 
                      finishCalled, runReturned, badExpects, terminated, uaf, 
                      seen >>

r4 == /\ pc[Runner] = "r4"
      /\ IF cur = None
            THEN /\ pc' = [pc EXCEPT ![Runner] = "r6"]
                 /\ UNCHANGED << opst, done, executed >>
            ELSE /\ done' = [done EXCEPT ![cur] = done[cur] + 1]
                 /\ opst' = [opst EXCEPT ![cur] = "executed"]
                 /\ executed' = Append(executed, cur)
                 /\ pc' = [pc EXCEPT ![Runner] = "r5"]
      /\ UNCHANGED << alive, state, queue, finisher, pushed, finishCalled, 
                      runReturned, badExpects, terminated, uaf, seen, cur >>

r5 == /\ pc[Runner] = "r5"
      /\ IF finisher = cur
            THEN /\ IF ~alive
                       THEN /\ uaf' = TRUE
                       ELSE /\ TRUE
                            /\ uaf' = uaf
                 /\ badExpects' = (badExpects \/ state \notin {"starting", "running"})
                 /\ state' = "finishing"
                 /\ finishCalled' = TRUE
            ELSE /\ TRUE
                 /\ UNCHANGED << state, finishCalled, badExpects, uaf >>
      /\ pc' = [pc EXCEPT ![Runner] = "r3"]
      /\ UNCHANGED << alive, queue, finisher, opst, done, pushed, executed, 
                      runReturned, terminated, seen, cur >>

r6 == /\ pc[Runner] = "r6"
      /\ runReturned' = TRUE
      /\ pc' = [pc EXCEPT ![Runner] = "r7"]
      /\ UNCHANGED << alive, state, queue, finisher, opst, done, pushed, 
                      executed, finishCalled, badExpects, terminated, uaf, 
                      seen, cur >>

r7 == /\ pc[Runner] = "r7"
      /\ terminated' = (Len(queue) # 0 \/ state = "running")
      /\ alive' = FALSE
      /\ pc' = [pc EXCEPT ![Runner] = "Done"]
      /\ UNCHANGED << state, queue, finisher, opst, done, pushed, executed, 
                      finishCalled, runReturned, badExpects, uaf, seen, cur >>

runner == r1 \/ r2 \/ r3 \/ r4 \/ r5 \/ r6 \/ r7

o1(self) == /\ pc[self] = "o1"
            /\ \/ /\ alive /\ (LatePush \/ ~finishCalled)
                  /\ IF ~alive
                        THEN /\ uaf' = TRUE
                        ELSE /\ TRUE
                             /\ uaf' = uaf
                  /\ queue' = Append(queue, self)
                  /\ pushed' = Append(pushed, self)
                  /\ opst' = [opst EXCEPT ![self] = "queued"]
               \/ /\ self # finisher
                  /\ UNCHANGED <<queue, opst, pushed, uaf>>
            /\ pc' = [pc EXCEPT ![self] = "o2"]
            /\ UNCHANGED << alive, state, finisher, done, executed, 
                            finishCalled, runReturned, badExpects, terminated, 
                            seen, cur >>

o2(self) == /\ pc[self] = "o2"
            /\ IF TouchAfterPublish /\ opst[self] # "idle"
                  THEN /\ IF ~alive
                             THEN /\ uaf' = TRUE
                             ELSE /\ TRUE
                                  /\ uaf' = uaf
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << alive, state, queue, finisher, opst, done, pushed, 
                            executed, finishCalled, runReturned, badExpects, 
                            terminated, seen, cur >>

op(self) == o1(self) \/ o2(self)

f1 == /\ pc[Finisher] = "f1"
      /\ finisher = Finisher
      /\ IF ~alive
            THEN /\ uaf' = TRUE
            ELSE /\ TRUE
                 /\ uaf' = uaf
      /\ badExpects' = (badExpects \/ state \notin {"starting", "running"})
      /\ state' = "finishing"
      /\ finishCalled' = TRUE
      /\ pc' = [pc EXCEPT ![Finisher] = "f2"]
      /\ UNCHANGED << alive, queue, finisher, opst, done, pushed, executed, 
                      runReturned, terminated, seen, cur >>

f2 == /\ pc[Finisher] = "f2"
      /\ IF TouchAfterPublish
            THEN /\ IF ~alive
                       THEN /\ uaf' = TRUE
                       ELSE /\ TRUE
                            /\ uaf' = uaf
            ELSE /\ TRUE
                 /\ uaf' = uaf
      /\ pc' = [pc EXCEPT ![Finisher] = "Done"]
      /\ UNCHANGED << alive, state, queue, finisher, opst, done, pushed, 
                      executed, finishCalled, runReturned, badExpects, 
                      terminated, seen, cur >>

fin == f1 \/ f2

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == runner \/ fin
           \/ (\E self \in Ops: op(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(runner)
        /\ \A self \in Ops : WF_vars(op(self))
        /\ WF_vars(fin)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

TypeOK ==
  /\ state \in {"starting", "running", "finishing", "finished"}
  /\ \A i \in 1..Len(queue) : queue[i] \in Ops

\* An operation is completed at most once.
AtMostOnce == \A o \in Ops : done[o] <= 1

\* Work is executed in the order it was pushed.
Fifo ==
  /\ Len(executed) <= Len(pushed)
  /\ SubSeq(pushed, 1, Len(executed)) = executed

\* run() and finish() are only called in the states their preconditions
\* allow.
ExpectsHold == ~badExpects

\* The destructor does not call terminate.
NoTerminate == ~terminated

\* The run_loop is not used after it is destroyed.
NoUseAfterDestroy == ~uaf

\* The state only moves forward.
StateOrder ==
  [][state' = state \/ <<state, state'>> \in
       { <<"starting", "running">>, <<"starting", "finishing">>,
         <<"running", "finishing">>, <<"finishing", "finished">> }]_vars

\* run() returns, and every operation that was started has completed.
Completes ==
  <>[](runReturned /\ \A o \in Ops : opst[o] # "queued")

=============================================================================
