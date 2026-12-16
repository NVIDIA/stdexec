---------------------------- MODULE SpawnFuture ----------------------------
(***************************************************************************)
(* The state shared by a spawned operation and its future                  *)
(* ([exec.spawn.future]).                                                  *)
(*                                                                         *)
(* spawn-future-state is allocated on the heap. It holds the spawned       *)
(* operation (the child), a stop source (ssource) and the child's result.  *)
(* Four operations on it race, and the draft describes each by which of    *)
(* the others happened before it:                                          *)
(*                                                                         *)
(*   complete         the child has completed and stored its result        *)
(*   consume          the future's operation was started                   *)
(*   try-set-stopped  the future's operation received a stop request       *)
(*   abandon          the future was destroyed without being started       *)
(*                                                                         *)
(* The draft says these behave as atomic operations in a single total      *)
(* order. But one can be called from inside another: abandon and           *)
(* try-cancel call ssource.request_stop(), which can run a stop callback   *)
(* in which the child completes and calls complete. So the model makes     *)
(* each operation's decision one atomic step, taken when the operation is  *)
(* called, and lets its effects follow. "X happened before" then means     *)
(* that X's decision was taken earlier.                                    *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Owner     constructs the state, which starts the child, then either   *)
(*             abandons the future or starts it (run).                     *)
(*   Worker    may complete the child later.                               *)
(*   Stopper   may request stop on the future's receiver's stop source.    *)
(*   Env       may destroy the future's operation state once its receiver  *)
(*             has been completed.                                         *)
(*                                                                         *)
(* The child is any conforming operation. It completes exactly once: in    *)
(* start, on Worker, or in a stop callback it registered with ssource's    *)
(* token. If the scope refuses the association the child is never started  *)
(* and the constructor completes it with stopped.                          *)
(*                                                                         *)
(* Fixes is a set of repairs. With the empty set the model follows the     *)
(* draft's wording:                                                        *)
(*                                                                         *)
(*   "tssKeepsState"      try-set-stopped completes the receiver but does  *)
(*                        not call destroy. The draft has it call destroy  *)
(*                        while the child is still running.                *)
(*   "completeWaits"      complete has no effects unless consume or        *)
(*                        abandon happened before it. The draft also       *)
(*                        requires that try-set-stopped did not, so a      *)
(*                        child that completes between an early stop       *)
(*                        request and consume destroys the state.          *)
(*   "cancelKeepsAlive"   try-cancel holds a reference to the state while  *)
(*                        it runs. The draft's try-cancel calls            *)
(*                        try-set-stopped after ssource.request_stop(),    *)
(*                        during which the state can be destroyed.         *)
(*   "abandonStopsFirst"  abandon calls ssource.request_stop() before it   *)
(*                        gives up the state. The draft does it after, so  *)
(*                        the state can be destroyed during the call.      *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  Owner, Worker, Stopper, Env,
  None,
  Fixes

ASSUME
  /\ Cardinality({Owner, Worker, Stopper, Env, None}) = 5
  /\ Fixes \subseteq
       {"tssKeepsState", "completeWaits", "cancelKeepsAlive",
        "abandonStopsFirst"}

TssKeepsState == "tssKeepsState" \in Fixes
CompleteWaits == "completeWaits" \in Fixes
CancelKeepsAlive == "cancelKeepsAlive" \in Fixes
AbandonStopsFirst == "abandonStopsFirst" \in Fixes

(*--algorithm SpawnFuture {
  variables
    \* spawn-future-state.
    sAlive = TRUE,
    refs = 1,                \* only "cancelKeepsAlive" raises it above one
    didComplete = FALSE,     \* which operations have been invoked
    didConsume = FALSE,
    didTss = FALSE,
    didAbandon = FALSE,
    registered = FALSE,      \* a receiver is registered
    result = "none",         \* "none", "value", "stopped"

    \* ssource.
    ssRequested = FALSE,
    ssNotifier = None,       \* the thread whose request_stop made the request

    \* The child.
    child = "idle",          \* "idle", "started", "claimed"
    childResult = "none",
    childCb = "none",        \* "none", "registered", "invoked", "removed"
    childCbRunning = None,

    \* The future's operation state and its receiver's stop state.
    fAlive = TRUE,
    outerRequested = FALSE,
    stopCb = "empty",        \* stopCallback: "empty", "registered",
                             \* "invoked", "inline", "reset"
    stopCbRunning = None,

    \* History.
    completions = << >>,     \* the completions of the future's receiver
    destroys = 0,            \* how many times the state was destroyed
    uaf = FALSE,             \* the state was used after it was destroyed
    fuaf = FALSE;            \* likewise for the future's operation state

  macro Touch() {
    if (~sAlive) { uaf := TRUE };
  }

  macro FTouch() {
    if (~fAlive) { fuaf := TRUE };
  }

  \* ssource.request_stop()
  procedure SsRequestStop() {
    rs1: Touch();
         if (ssRequested) {
           return;
         } else {
           ssRequested := TRUE;
           ssNotifier := self;
         };
    rs2: Touch();
         if (childCb = "registered") {
           childCb := "invoked";
           childCbRunning := self;
         } else {
           ssNotifier := None;
           return;
         };
    rs3: call ChildStopCallback();
    rs4: childCbRunning := None;
         goto rs2;
  }

  \* The child's stop callback: complete now, with stopped, unless the child
  \* has already completed.
  procedure ChildStopCallback() {
    cc1: if (child = "started") {
           child := "claimed";
           childResult := "stopped";
           call ChildFinish();
         };
    cc2: return;
  }

  \* A child that has decided how it completes: deregister its stop callback,
  \* then complete spawn-future-receiver, which stores the result and calls
  \* complete.
  procedure ChildFinish() {
    cf1: if (childCb # "none") {
           Touch();
           if (childCb = "registered") { childCb := "removed" };
         };
    cf2: await childCbRunning \in {None, self};
    cf3: Touch();
         result := childResult;
         call SComplete();
    cf4: return;
  }

  \* start(op)
  procedure StartChild() {
    st1: child := "started";
         either {
           Touch();
           childCb := "registered";
         } or {
           skip;
         };
    st2: \* The child may complete before start returns.
         either {
           await child = "started";
           child := "claimed";
           with (r \in {"value", "stopped"}) { childResult := r };
           call ChildFinish();
         } or {
           skip;
         };
    st3: return;
  }

  \* destroy()
  procedure Destroy() {
    ds1: if (~sAlive) {
           uaf := TRUE;
           destroys := destroys + 1;
         } else if (refs = 1) {
           refs := 0;
           sAlive := FALSE;
           destroys := destroys + 1;
         } else {
           refs := refs - 1;
         };
         return;
  }

  \* future-operation::set-complete, reached through the registered receiver.
  procedure SetComplete(kind) {
    sc1: FTouch();
         if (stopCb = "registered") { stopCb := "reset" };
    sc2: \* stopCallback.reset() waits for a callback on another thread.
         await stopCbRunning \in {None, self};
         stopCb := "reset";
         completions := Append(completions, kind);
         return;
  }

  \* Complete the receiver with the stored result, then destroy().
  procedure Deliver() {
    dl1: Touch();
         call SetComplete(result);
    dl2: call Destroy();
    dl3: return;
  }

  \* complete()
  procedure SComplete()
    variable cbr = "none";
  {
    cp1: Touch();
         if (  (CompleteWaits /\ ~didConsume /\ ~didAbandon)
            \/ (~CompleteWaits /\ ~didConsume /\ ~didTss /\ ~didAbandon)) {
           cbr := "none";
         } else if (didConsume /\ ~didTss) {
           registered := FALSE;
           cbr := "deliver";
         } else {
           cbr := "destroy";
         };
         didComplete := TRUE;
    cp2: if (cbr = "deliver") {
           call Deliver();
         } else if (cbr = "destroy") {
           call Destroy();
         };
    cp3: return;
  }

  \* consume(rcvr)
  procedure SConsume()
    variable nbr = "none";
  {
    cs1: Touch();
         if (~didComplete /\ ~didTss) {
           registered := TRUE;
           nbr := "none";
         } else if (didTss /\ ~didComplete) {
           nbr := "stopped";
         } else {
           nbr := "deliver";
         };
         didConsume := TRUE;
    cs2: if (nbr = "stopped") {
           call SetComplete("stopped");
         } else if (nbr = "deliver") {
           call Deliver();
         };
    cs3: return;
  }

  \* try-set-stopped()
  procedure STrySetStopped()
    variable tbr = "none";
  {
    ts1: Touch();
         if (didConsume /\ ~didComplete) {
           registered := FALSE;
           tbr := "stop";
         } else {
           tbr := "none";
         };
         didTss := TRUE;
    ts2: if (tbr = "stop") {
           call SetComplete("stopped");
         };
    ts3: if (tbr = "stop" /\ ~TssKeepsState) {
           call Destroy();
         };
    ts4: return;
  }

  \* abandon()
  procedure SAbandon()
    variable abr = "none";
  {
    ab1: if (AbandonStopsFirst) {
           call SsRequestStop();
         };
    ab2: Touch();
         if (didComplete) { abr := "destroy" } else { abr := "stop" };
         didAbandon := TRUE;
    ab3: if (abr = "destroy") {
           call Destroy();
         } else if (~AbandonStopsFirst) {
           call SsRequestStop();
         };
    ab4: return;
  }

  \* try-cancel(): ssource.request_stop(); try-set-stopped();
  procedure TryCancel() {
    tc1: Touch();
         if (CancelKeepsAlive) { refs := refs + 1 };
    tc2: call SsRequestStop();
    tc3: call STrySetStopped();
    tc4: if (CancelKeepsAlive) {
           call Destroy();
         };
    tc5: return;
  }

  fair process (owner = Owner) {
    o1: \* The constructor of spawn-future-state.
        either {
          call StartChild();               \* associated: start(op)
        } or {
          result := "stopped";             \* set_stopped(receiver-t(this))
          call SComplete();
        };
    o2: either {
          call SAbandon();                 \* the future is destroyed unused
          goto o6;
        } or {
          skip;                            \* the future is started: run()
        };
    o3: \* stopCallback.emplace(get_stop_token(rcvr), callback(state.get()))
        FTouch();
        if (outerRequested) {
          stopCb := "inline";
          stopCbRunning := Owner;
          call TryCancel();
        } else {
          stopCb := "registered";
          goto o5;
        };
    o4: stopCbRunning := None;
    o5: call SConsume();                   \* state.release()->consume(inner)
    o6: skip;
  }

  \* The child completes on another thread.
  fair process (worker = Worker) {
    w1: await child = "started";
        child := "claimed";
        with (r \in {"value", "stopped"}) { childResult := r };
    w2: call ChildFinish();
    w3: skip;
  }

  \* A stop request on the future's receiver's stop source, or none at all.
  fair process (stopper = Stopper) {
    s1: either {
          outerRequested := TRUE;
          if (stopCb = "registered") {
            stopCb := "invoked";
            stopCbRunning := Stopper;
          } else {
            goto s4;
          };
        } or {
          goto s4;
        };
    s2: call TryCancel();                  \* callback: state->try-cancel()
    s3: stopCbRunning := None;
    s4: skip;
  }

  \* The future's operation state is destroyed after its receiver completes.
  fair process (env = Env) {
    e1: await fAlive /\ completions # << >>;
        fAlive := FALSE;
  }
} *)
\* BEGIN TRANSLATION
CONSTANT defaultInitValue
VARIABLES pc, sAlive, refs, didComplete, didConsume, didTss, didAbandon, 
          registered, result, ssRequested, ssNotifier, child, childResult, 
          childCb, childCbRunning, fAlive, outerRequested, stopCb, 
          stopCbRunning, completions, destroys, uaf, fuaf, stack, kind, cbr, 
          nbr, tbr, abr

vars == << pc, sAlive, refs, didComplete, didConsume, didTss, didAbandon, 
           registered, result, ssRequested, ssNotifier, child, childResult, 
           childCb, childCbRunning, fAlive, outerRequested, stopCb, 
           stopCbRunning, completions, destroys, uaf, fuaf, stack, kind, cbr, 
           nbr, tbr, abr >>

ProcSet == {Owner} \cup {Worker} \cup {Stopper} \cup {Env}

Init == (* Global variables *)
        /\ sAlive = TRUE
        /\ refs = 1
        /\ didComplete = FALSE
        /\ didConsume = FALSE
        /\ didTss = FALSE
        /\ didAbandon = FALSE
        /\ registered = FALSE
        /\ result = "none"
        /\ ssRequested = FALSE
        /\ ssNotifier = None
        /\ child = "idle"
        /\ childResult = "none"
        /\ childCb = "none"
        /\ childCbRunning = None
        /\ fAlive = TRUE
        /\ outerRequested = FALSE
        /\ stopCb = "empty"
        /\ stopCbRunning = None
        /\ completions = << >>
        /\ destroys = 0
        /\ uaf = FALSE
        /\ fuaf = FALSE
        (* Procedure SetComplete *)
        /\ kind = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure SComplete *)
        /\ cbr = [ self \in ProcSet |-> "none"]
        (* Procedure SConsume *)
        /\ nbr = [ self \in ProcSet |-> "none"]
        (* Procedure STrySetStopped *)
        /\ tbr = [ self \in ProcSet |-> "none"]
        (* Procedure SAbandon *)
        /\ abr = [ self \in ProcSet |-> "none"]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = Owner -> "o1"
                                        [] self = Worker -> "w1"
                                        [] self = Stopper -> "s1"
                                        [] self = Env -> "e1"]

rs1(self) == /\ pc[self] = "rs1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF ssRequested
                   THEN /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                        /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                        /\ UNCHANGED << ssRequested, ssNotifier >>
                   ELSE /\ ssRequested' = TRUE
                        /\ ssNotifier' = self
                        /\ pc' = [pc EXCEPT ![self] = "rs2"]
                        /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, child, 
                             childResult, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, kind, cbr, nbr, tbr, 
                             abr >>

rs2(self) == /\ pc[self] = "rs2"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF childCb = "registered"
                   THEN /\ childCb' = "invoked"
                        /\ childCbRunning' = self
                        /\ pc' = [pc EXCEPT ![self] = "rs3"]
                        /\ UNCHANGED << ssNotifier, stack >>
                   ELSE /\ ssNotifier' = None
                        /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                        /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                        /\ UNCHANGED << childCb, childCbRunning >>
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             child, childResult, fAlive, outerRequested, 
                             stopCb, stopCbRunning, completions, destroys, 
                             fuaf, kind, cbr, nbr, tbr, abr >>

rs3(self) == /\ pc[self] = "rs3"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildStopCallback",
                                                      pc        |->  "rs4" ] >>
                                                  \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "cc1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

rs4(self) == /\ pc[self] = "rs4"
             /\ childCbRunning' = None
             /\ pc' = [pc EXCEPT ![self] = "rs2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, uaf, fuaf, stack, kind, 
                             cbr, nbr, tbr, abr >>

SsRequestStop(self) == rs1(self) \/ rs2(self) \/ rs3(self) \/ rs4(self)

cc1(self) == /\ pc[self] = "cc1"
             /\ IF child = "started"
                   THEN /\ child' = "claimed"
                        /\ childResult' = "stopped"
                        /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                                 pc        |->  "cc2" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "cf1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "cc2"]
                        /\ UNCHANGED << child, childResult, stack >>
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, uaf, fuaf, kind, cbr, nbr, 
                             tbr, abr >>

cc2(self) == /\ pc[self] = "cc2"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

ChildStopCallback(self) == cc1(self) \/ cc2(self)

cf1(self) == /\ pc[self] = "cf1"
             /\ IF childCb # "none"
                   THEN /\ IF ~sAlive
                              THEN /\ uaf' = TRUE
                              ELSE /\ TRUE
                                   /\ uaf' = uaf
                        /\ IF childCb = "registered"
                              THEN /\ childCb' = "removed"
                              ELSE /\ TRUE
                                   /\ UNCHANGED childCb
                   ELSE /\ TRUE
                        /\ UNCHANGED << childCb, uaf >>
             /\ pc' = [pc EXCEPT ![self] = "cf2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCbRunning, 
                             fAlive, outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, cbr, 
                             nbr, tbr, abr >>

cf2(self) == /\ pc[self] = "cf2"
             /\ childCbRunning \in {None, self}
             /\ pc' = [pc EXCEPT ![self] = "cf3"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             stack, kind, cbr, nbr, tbr, abr >>

cf3(self) == /\ pc[self] = "cf3"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ result' = childResult
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SComplete",
                                                      pc        |->  "cf4",
                                                      cbr       |->  cbr[self] ] >>
                                                  \o stack[self]]
             /\ cbr' = [cbr EXCEPT ![self] = "none"]
             /\ pc' = [pc EXCEPT ![self] = "cp1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, ssRequested, ssNotifier, 
                             child, childResult, childCb, childCbRunning, 
                             fAlive, outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, kind, nbr, tbr, abr >>

cf4(self) == /\ pc[self] = "cf4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

ChildFinish(self) == cf1(self) \/ cf2(self) \/ cf3(self) \/ cf4(self)

st1(self) == /\ pc[self] = "st1"
             /\ child' = "started"
             /\ \/ /\ IF ~sAlive
                         THEN /\ uaf' = TRUE
                         ELSE /\ TRUE
                              /\ uaf' = uaf
                   /\ childCb' = "registered"
                \/ /\ TRUE
                   /\ UNCHANGED <<childCb, uaf>>
             /\ pc' = [pc EXCEPT ![self] = "st2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, childResult, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, cbr, 
                             nbr, tbr, abr >>

st2(self) == /\ pc[self] = "st2"
             /\ \/ /\ child = "started"
                   /\ child' = "claimed"
                   /\ \E r \in {"value", "stopped"}:
                        childResult' = r
                   /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                            pc        |->  "st3" ] >>
                                                        \o stack[self]]
                   /\ pc' = [pc EXCEPT ![self] = "cf1"]
                \/ /\ TRUE
                   /\ pc' = [pc EXCEPT ![self] = "st3"]
                   /\ UNCHANGED <<child, childResult, stack>>
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, uaf, fuaf, kind, cbr, nbr, 
                             tbr, abr >>

st3(self) == /\ pc[self] = "st3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

StartChild(self) == st1(self) \/ st2(self) \/ st3(self)

ds1(self) == /\ pc[self] = "ds1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                        /\ destroys' = destroys + 1
                        /\ UNCHANGED << sAlive, refs >>
                   ELSE /\ IF refs = 1
                              THEN /\ refs' = 0
                                   /\ sAlive' = FALSE
                                   /\ destroys' = destroys + 1
                              ELSE /\ refs' = refs - 1
                                   /\ UNCHANGED << sAlive, destroys >>
                        /\ uaf' = uaf
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << didComplete, didConsume, didTss, didAbandon, 
                             registered, result, ssRequested, ssNotifier, 
                             child, childResult, childCb, childCbRunning, 
                             fAlive, outerRequested, stopCb, stopCbRunning, 
                             completions, fuaf, kind, cbr, nbr, tbr, abr >>

Destroy(self) == ds1(self)

sc1(self) == /\ pc[self] = "sc1"
             /\ IF ~fAlive
                   THEN /\ fuaf' = TRUE
                   ELSE /\ TRUE
                        /\ fuaf' = fuaf
             /\ IF stopCb = "registered"
                   THEN /\ stopCb' = "reset"
                   ELSE /\ TRUE
                        /\ UNCHANGED stopCb
             /\ pc' = [pc EXCEPT ![self] = "sc2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, 
                             stopCbRunning, completions, destroys, uaf, stack, 
                             kind, cbr, nbr, tbr, abr >>

sc2(self) == /\ pc[self] = "sc2"
             /\ stopCbRunning \in {None, self}
             /\ stopCb' = "reset"
             /\ completions' = Append(completions, kind[self])
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ kind' = [kind EXCEPT ![self] = Head(stack[self]).kind]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, 
                             stopCbRunning, destroys, uaf, fuaf, cbr, nbr, tbr, 
                             abr >>

SetComplete(self) == sc1(self) \/ sc2(self)

dl1(self) == /\ pc[self] = "dl1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ /\ kind' = [kind EXCEPT ![self] = result]
                /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SetComplete",
                                                         pc        |->  "dl2",
                                                         kind      |->  kind[self] ] >>
                                                     \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "sc1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, fuaf, cbr, 
                             nbr, tbr, abr >>

dl2(self) == /\ pc[self] = "dl2"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                      pc        |->  "dl3" ] >>
                                                  \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "ds1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

dl3(self) == /\ pc[self] = "dl3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

Deliver(self) == dl1(self) \/ dl2(self) \/ dl3(self)

cp1(self) == /\ pc[self] = "cp1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF    (CompleteWaits /\ ~didConsume /\ ~didAbandon)
                   \/ (~CompleteWaits /\ ~didConsume /\ ~didTss /\ ~didAbandon)
                   THEN /\ cbr' = [cbr EXCEPT ![self] = "none"]
                        /\ UNCHANGED registered
                   ELSE /\ IF didConsume /\ ~didTss
                              THEN /\ registered' = FALSE
                                   /\ cbr' = [cbr EXCEPT ![self] = "deliver"]
                              ELSE /\ cbr' = [cbr EXCEPT ![self] = "destroy"]
                                   /\ UNCHANGED registered
             /\ didComplete' = TRUE
             /\ pc' = [pc EXCEPT ![self] = "cp2"]
             /\ UNCHANGED << sAlive, refs, didConsume, didTss, didAbandon, 
                             result, ssRequested, ssNotifier, child, 
                             childResult, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, nbr, 
                             tbr, abr >>

cp2(self) == /\ pc[self] = "cp2"
             /\ IF cbr[self] = "deliver"
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Deliver",
                                                                 pc        |->  "cp3" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "dl1"]
                   ELSE /\ IF cbr[self] = "destroy"
                              THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                                            pc        |->  "cp3" ] >>
                                                                        \o stack[self]]
                                   /\ pc' = [pc EXCEPT ![self] = "ds1"]
                              ELSE /\ pc' = [pc EXCEPT ![self] = "cp3"]
                                   /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

cp3(self) == /\ pc[self] = "cp3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ cbr' = [cbr EXCEPT ![self] = Head(stack[self]).cbr]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, nbr, tbr, abr >>

SComplete(self) == cp1(self) \/ cp2(self) \/ cp3(self)

cs1(self) == /\ pc[self] = "cs1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF ~didComplete /\ ~didTss
                   THEN /\ registered' = TRUE
                        /\ nbr' = [nbr EXCEPT ![self] = "none"]
                   ELSE /\ IF didTss /\ ~didComplete
                              THEN /\ nbr' = [nbr EXCEPT ![self] = "stopped"]
                              ELSE /\ nbr' = [nbr EXCEPT ![self] = "deliver"]
                        /\ UNCHANGED registered
             /\ didConsume' = TRUE
             /\ pc' = [pc EXCEPT ![self] = "cs2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didTss, didAbandon, 
                             result, ssRequested, ssNotifier, child, 
                             childResult, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, cbr, 
                             tbr, abr >>

cs2(self) == /\ pc[self] = "cs2"
             /\ IF nbr[self] = "stopped"
                   THEN /\ /\ kind' = [kind EXCEPT ![self] = "stopped"]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SetComplete",
                                                                    pc        |->  "cs3",
                                                                    kind      |->  kind[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "sc1"]
                   ELSE /\ IF nbr[self] = "deliver"
                              THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Deliver",
                                                                            pc        |->  "cs3" ] >>
                                                                        \o stack[self]]
                                   /\ pc' = [pc EXCEPT ![self] = "dl1"]
                              ELSE /\ pc' = [pc EXCEPT ![self] = "cs3"]
                                   /\ stack' = stack
                        /\ kind' = kind
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             cbr, nbr, tbr, abr >>

cs3(self) == /\ pc[self] = "cs3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ nbr' = [nbr EXCEPT ![self] = Head(stack[self]).nbr]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, tbr, abr >>

SConsume(self) == cs1(self) \/ cs2(self) \/ cs3(self)

ts1(self) == /\ pc[self] = "ts1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF didConsume /\ ~didComplete
                   THEN /\ registered' = FALSE
                        /\ tbr' = [tbr EXCEPT ![self] = "stop"]
                   ELSE /\ tbr' = [tbr EXCEPT ![self] = "none"]
                        /\ UNCHANGED registered
             /\ didTss' = TRUE
             /\ pc' = [pc EXCEPT ![self] = "ts2"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didAbandon, 
                             result, ssRequested, ssNotifier, child, 
                             childResult, childCb, childCbRunning, fAlive, 
                             outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, cbr, 
                             nbr, abr >>

ts2(self) == /\ pc[self] = "ts2"
             /\ IF tbr[self] = "stop"
                   THEN /\ /\ kind' = [kind EXCEPT ![self] = "stopped"]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SetComplete",
                                                                    pc        |->  "ts3",
                                                                    kind      |->  kind[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "sc1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "ts3"]
                        /\ UNCHANGED << stack, kind >>
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             cbr, nbr, tbr, abr >>

ts3(self) == /\ pc[self] = "ts3"
             /\ IF tbr[self] = "stop" /\ ~TssKeepsState
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                                 pc        |->  "ts4" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "ds1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "ts4"]
                        /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

ts4(self) == /\ pc[self] = "ts4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ tbr' = [tbr EXCEPT ![self] = Head(stack[self]).tbr]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, abr >>

STrySetStopped(self) == ts1(self) \/ ts2(self) \/ ts3(self) \/ ts4(self)

ab1(self) == /\ pc[self] = "ab1"
             /\ IF AbandonStopsFirst
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SsRequestStop",
                                                                 pc        |->  "ab2" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "rs1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "ab2"]
                        /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

ab2(self) == /\ pc[self] = "ab2"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF didComplete
                   THEN /\ abr' = [abr EXCEPT ![self] = "destroy"]
                   ELSE /\ abr' = [abr EXCEPT ![self] = "stop"]
             /\ didAbandon' = TRUE
             /\ pc' = [pc EXCEPT ![self] = "ab3"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             registered, result, ssRequested, ssNotifier, 
                             child, childResult, childCb, childCbRunning, 
                             fAlive, outerRequested, stopCb, stopCbRunning, 
                             completions, destroys, fuaf, stack, kind, cbr, 
                             nbr, tbr >>

ab3(self) == /\ pc[self] = "ab3"
             /\ IF abr[self] = "destroy"
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                                 pc        |->  "ab4" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "ds1"]
                   ELSE /\ IF ~AbandonStopsFirst
                              THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SsRequestStop",
                                                                            pc        |->  "ab4" ] >>
                                                                        \o stack[self]]
                                   /\ pc' = [pc EXCEPT ![self] = "rs1"]
                              ELSE /\ pc' = [pc EXCEPT ![self] = "ab4"]
                                   /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

ab4(self) == /\ pc[self] = "ab4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ abr' = [abr EXCEPT ![self] = Head(stack[self]).abr]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr >>

SAbandon(self) == ab1(self) \/ ab2(self) \/ ab3(self) \/ ab4(self)

tc1(self) == /\ pc[self] = "tc1"
             /\ IF ~sAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF CancelKeepsAlive
                   THEN /\ refs' = refs + 1
                   ELSE /\ TRUE
                        /\ refs' = refs
             /\ pc' = [pc EXCEPT ![self] = "tc2"]
             /\ UNCHANGED << sAlive, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, fuaf, stack, 
                             kind, cbr, nbr, tbr, abr >>

tc2(self) == /\ pc[self] = "tc2"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "SsRequestStop",
                                                      pc        |->  "tc3" ] >>
                                                  \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "rs1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

tc3(self) == /\ pc[self] = "tc3"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "STrySetStopped",
                                                      pc        |->  "tc4",
                                                      tbr       |->  tbr[self] ] >>
                                                  \o stack[self]]
             /\ tbr' = [tbr EXCEPT ![self] = "none"]
             /\ pc' = [pc EXCEPT ![self] = "ts1"]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, abr >>

tc4(self) == /\ pc[self] = "tc4"
             /\ IF CancelKeepsAlive
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                                 pc        |->  "tc5" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "ds1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "tc5"]
                        /\ stack' = stack
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

tc5(self) == /\ pc[self] = "tc5"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                             didAbandon, registered, result, ssRequested, 
                             ssNotifier, child, childResult, childCb, 
                             childCbRunning, fAlive, outerRequested, stopCb, 
                             stopCbRunning, completions, destroys, uaf, fuaf, 
                             kind, cbr, nbr, tbr, abr >>

TryCancel(self) == tc1(self) \/ tc2(self) \/ tc3(self) \/ tc4(self)
                      \/ tc5(self)

o1 == /\ pc[Owner] = "o1"
      /\ \/ /\ stack' = [stack EXCEPT ![Owner] = << [ procedure |->  "StartChild",
                                                      pc        |->  "o2" ] >>
                                                  \o stack[Owner]]
            /\ pc' = [pc EXCEPT ![Owner] = "st1"]
            /\ UNCHANGED <<result, cbr>>
         \/ /\ result' = "stopped"
            /\ stack' = [stack EXCEPT ![Owner] = << [ procedure |->  "SComplete",
                                                      pc        |->  "o2",
                                                      cbr       |->  cbr[Owner] ] >>
                                                  \o stack[Owner]]
            /\ cbr' = [cbr EXCEPT ![Owner] = "none"]
            /\ pc' = [pc EXCEPT ![Owner] = "cp1"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, ssRequested, ssNotifier, child, 
                      childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, kind, nbr, tbr, abr >>

o2 == /\ pc[Owner] = "o2"
      /\ \/ /\ stack' = [stack EXCEPT ![Owner] = << [ procedure |->  "SAbandon",
                                                      pc        |->  "o6",
                                                      abr       |->  abr[Owner] ] >>
                                                  \o stack[Owner]]
            /\ abr' = [abr EXCEPT ![Owner] = "none"]
            /\ pc' = [pc EXCEPT ![Owner] = "ab1"]
         \/ /\ TRUE
            /\ pc' = [pc EXCEPT ![Owner] = "o3"]
            /\ UNCHANGED <<stack, abr>>
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, kind, cbr, nbr, tbr >>

o3 == /\ pc[Owner] = "o3"
      /\ IF ~fAlive
            THEN /\ fuaf' = TRUE
            ELSE /\ TRUE
                 /\ fuaf' = fuaf
      /\ IF outerRequested
            THEN /\ stopCb' = "inline"
                 /\ stopCbRunning' = Owner
                 /\ stack' = [stack EXCEPT ![Owner] = << [ procedure |->  "TryCancel",
                                                           pc        |->  "o4" ] >>
                                                       \o stack[Owner]]
                 /\ pc' = [pc EXCEPT ![Owner] = "tc1"]
            ELSE /\ stopCb' = "registered"
                 /\ pc' = [pc EXCEPT ![Owner] = "o5"]
                 /\ UNCHANGED << stopCbRunning, stack >>
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, completions, destroys, uaf, kind, cbr, 
                      nbr, tbr, abr >>

o4 == /\ pc[Owner] = "o4"
      /\ stopCbRunning' = None
      /\ pc' = [pc EXCEPT ![Owner] = "o5"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, completions, destroys, uaf, fuaf, 
                      stack, kind, cbr, nbr, tbr, abr >>

o5 == /\ pc[Owner] = "o5"
      /\ stack' = [stack EXCEPT ![Owner] = << [ procedure |->  "SConsume",
                                                pc        |->  "o6",
                                                nbr       |->  nbr[Owner] ] >>
                                            \o stack[Owner]]
      /\ nbr' = [nbr EXCEPT ![Owner] = "none"]
      /\ pc' = [pc EXCEPT ![Owner] = "cs1"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, kind, cbr, tbr, abr >>

o6 == /\ pc[Owner] = "o6"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Owner] = "Done"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, stack, kind, cbr, nbr, tbr, abr >>

owner == o1 \/ o2 \/ o3 \/ o4 \/ o5 \/ o6

w1 == /\ pc[Worker] = "w1"
      /\ child = "started"
      /\ child' = "claimed"
      /\ \E r \in {"value", "stopped"}:
           childResult' = r
      /\ pc' = [pc EXCEPT ![Worker] = "w2"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      childCb, childCbRunning, fAlive, outerRequested, stopCb, 
                      stopCbRunning, completions, destroys, uaf, fuaf, stack, 
                      kind, cbr, nbr, tbr, abr >>

w2 == /\ pc[Worker] = "w2"
      /\ stack' = [stack EXCEPT ![Worker] = << [ procedure |->  "ChildFinish",
                                                 pc        |->  "w3" ] >>
                                             \o stack[Worker]]
      /\ pc' = [pc EXCEPT ![Worker] = "cf1"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, kind, cbr, nbr, tbr, abr >>

w3 == /\ pc[Worker] = "w3"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Worker] = "Done"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, stack, kind, cbr, nbr, tbr, abr >>

worker == w1 \/ w2 \/ w3

s1 == /\ pc[Stopper] = "s1"
      /\ \/ /\ outerRequested' = TRUE
            /\ IF stopCb = "registered"
                  THEN /\ stopCb' = "invoked"
                       /\ stopCbRunning' = Stopper
                       /\ pc' = [pc EXCEPT ![Stopper] = "s2"]
                  ELSE /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
                       /\ UNCHANGED << stopCb, stopCbRunning >>
         \/ /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
            /\ UNCHANGED <<outerRequested, stopCb, stopCbRunning>>
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      completions, destroys, uaf, fuaf, stack, kind, cbr, nbr, 
                      tbr, abr >>

s2 == /\ pc[Stopper] = "s2"
      /\ stack' = [stack EXCEPT ![Stopper] = << [ procedure |->  "TryCancel",
                                                  pc        |->  "s3" ] >>
                                              \o stack[Stopper]]
      /\ pc' = [pc EXCEPT ![Stopper] = "tc1"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, kind, cbr, nbr, tbr, abr >>

s3 == /\ pc[Stopper] = "s3"
      /\ stopCbRunning' = None
      /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, completions, destroys, uaf, fuaf, 
                      stack, kind, cbr, nbr, tbr, abr >>

s4 == /\ pc[Stopper] = "s4"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Stopper] = "Done"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, fAlive, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, stack, kind, cbr, nbr, tbr, abr >>

stopper == s1 \/ s2 \/ s3 \/ s4

e1 == /\ pc[Env] = "e1"
      /\ fAlive /\ completions # << >>
      /\ fAlive' = FALSE
      /\ pc' = [pc EXCEPT ![Env] = "Done"]
      /\ UNCHANGED << sAlive, refs, didComplete, didConsume, didTss, 
                      didAbandon, registered, result, ssRequested, ssNotifier, 
                      child, childResult, childCb, childCbRunning, 
                      outerRequested, stopCb, stopCbRunning, completions, 
                      destroys, uaf, fuaf, stack, kind, cbr, nbr, tbr, abr >>

env == e1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == owner \/ worker \/ stopper \/ env
           \/ (\E self \in ProcSet:  \/ SsRequestStop(self)
                                     \/ ChildStopCallback(self)
                                     \/ ChildFinish(self) \/ StartChild(self)
                                     \/ Destroy(self) \/ SetComplete(self)
                                     \/ Deliver(self) \/ SComplete(self)
                                     \/ SConsume(self) \/ STrySetStopped(self)
                                     \/ SAbandon(self) \/ TryCancel(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(owner)
           /\ WF_vars(StartChild(Owner))
           /\ WF_vars(SComplete(Owner))
           /\ WF_vars(SAbandon(Owner))
           /\ WF_vars(TryCancel(Owner))
           /\ WF_vars(SConsume(Owner))
           /\ WF_vars(ChildFinish(Owner))
           /\ WF_vars(Destroy(Owner))
           /\ WF_vars(SetComplete(Owner))
           /\ WF_vars(Deliver(Owner))
           /\ WF_vars(SsRequestStop(Owner))
           /\ WF_vars(ChildStopCallback(Owner))
           /\ WF_vars(STrySetStopped(Owner))
        /\ /\ WF_vars(worker)
           /\ WF_vars(ChildFinish(Worker))
           /\ WF_vars(Destroy(Worker))
           /\ WF_vars(SetComplete(Worker))
           /\ WF_vars(Deliver(Worker))
           /\ WF_vars(SComplete(Worker))
        /\ /\ WF_vars(stopper)
           /\ WF_vars(TryCancel(Stopper))
           /\ WF_vars(SsRequestStop(Stopper))
           /\ WF_vars(ChildStopCallback(Stopper))
           /\ WF_vars(ChildFinish(Stopper))
           /\ WF_vars(Destroy(Stopper))
           /\ WF_vars(SetComplete(Stopper))
           /\ WF_vars(Deliver(Stopper))
           /\ WF_vars(SComplete(Stopper))
           /\ WF_vars(STrySetStopped(Stopper))
        /\ WF_vars(env)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* The future's receiver is completed at most once.
AtMostOnce == Len(completions) <= 1

\* The state is not used after it is destroyed, and is destroyed once.
NoUseAfterDestroy == ~uaf
DestroyedAtMostOnce == destroys <= 1

\* The future's operation state is not used after it is destroyed.
NoFutureUseAfterDestroy == ~fuaf

\* The state holds the child's operation state, so it must outlive the
\* child: it is destroyed only after complete has been called.
OutlivesChild == ~sAlive => didComplete

\* An abandoned future's receiver is never completed.
AbandonedIsSilent == didAbandon => completions = << >>

\* A value reaches the future's receiver only if the child sent one, and
\* stopped only if the child sent it or the future was asked to stop.
ResultMatches ==
  completions # << >> =>
    /\ completions[1] = "value" => result = "value"
    /\ completions[1] = "stopped" => (result = "stopped" \/ didTss)

\* In the end the state is destroyed, a started future's receiver has been
\* completed, and every call has returned.
Finishes ==
  <>[](/\ destroys = 1
       /\ didConsume => Len(completions) = 1
       /\ \A p \in ProcSet : stack[p] = << >>)

=============================================================================
