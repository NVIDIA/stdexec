-------------------------------- MODULE Task --------------------------------
(***************************************************************************)
(* Completion and cancellation of a task ([exec.task]).                    *)
(*                                                                         *)
(* A task is connected to a receiver and started. Its coroutine either     *)
(* finishes at once or awaits one child sender and then finishes. The      *)
(* model covers what happens around that: how a stop request on the        *)
(* receiver's token reaches the child, on which thread the coroutine is    *)
(* resumed, and in which order the coroutine frame, the stop source and    *)
(* the operation state are destroyed.                                      *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Main      calls start, which resumes the coroutine.                   *)
(*   Stopper   may request stop on the receiver's stop source.             *)
(*   Worker    may complete the child.                                     *)
(*   Sched     the task's start scheduler, when it is not the inline       *)
(*             scheduler. It resumes the coroutine after the child has     *)
(*             completed ([exec.affine]).                                  *)
(*   Env       may destroy the operation state once the receiver has been  *)
(*             completed. The completing thread may also do so, before the *)
(*             receiver's completion function returns.                     *)
(*                                                                         *)
(* The child is any conforming operation. It lives in the coroutine frame. *)
(* Once started it completes exactly once, with a value, an error or       *)
(* stopped: in start, on the worker, or in a stop callback that it         *)
(* registered with the token the task gave it. It deregisters that         *)
(* callback before it completes.                                           *)
(*                                                                         *)
(* A completion of the task destroys the coroutine frame and then calls    *)
(* the receiver ([task.promise]: final_suspend, unhandled_stopped).        *)
(*                                                                         *)
(* The draft gives no algorithm for the stop token. [task.state] says only *)
(* that, when the receiver's token is of another type than the task's, the *)
(* state's source member is initialized "such that" its stop_requested and *)
(* stop_possible return what the receiver's token returns. The constants   *)
(* choose a reading and a design:                                          *)
(*                                                                         *)
(*   Bridge  "sameToken"  The types are the same. The child gets the       *)
(*                        receiver's token and the task has no source.     *)
(*           "snapshot"   The literal reading: the source is given the     *)
(*                        receiver's stop state as it is when the source   *)
(*                        is initialized, and nothing afterwards.          *)
(*           "callback"   A stop callback on the receiver's token calls    *)
(*                        request_stop on the source.                      *)
(*   SourceIn             Where the source lives: "state", as in the       *)
(*                        draft, or "frame", the coroutine frame, as in    *)
(*                        stdexec.                                         *)
(*   ResetFirst           The stop callback is deregistered before the     *)
(*                        frame is destroyed, as in stdexec. Otherwise it  *)
(*                        is a member of the state that is destroyed with  *)
(*                        it, before the source.                           *)
(*   SyncDestructor       The destructor of the source cooperates with a   *)
(*                        request_stop that is executing (see WhenAll.tla  *)
(*                        and cplusplus/sender-receiver#300).              *)
(*   NullsHandle          A completion clears the state's handle when it   *)
(*                        destroys the frame. The draft says               *)
(*                        "st.handle.destroy()" and leaves the handle set, *)
(*                        and the state's destructor destroys the frame    *)
(*                        "if (handle)".                                   *)
(*   Scheds               Whether the start scheduler may be the inline    *)
(*                        scheduler (TRUE), another one (FALSE), or both.  *)
(*   Alone                Whether the child may complete without being     *)
(*                        asked to stop (TRUE), may wait for a stop        *)
(*                        request forever (FALSE), or both.                *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  Main, Stopper, Worker, Sched, Env,
  None,
  Bridge, SourceIn, ResetFirst, SyncDestructor, NullsHandle, Scheds, Alone

ASSUME
  /\ Cardinality({Main, Stopper, Worker, Sched, Env, None}) = 6
  /\ Bridge \in {"sameToken", "snapshot", "callback"}
  /\ SourceIn \in {"state", "frame"}
  /\ ResetFirst \in BOOLEAN /\ SyncDestructor \in BOOLEAN
  /\ NullsHandle \in BOOLEAN
  /\ Scheds \subseteq BOOLEAN /\ Scheds # {}
  /\ Alone \subseteq BOOLEAN /\ Alone # {}

\* The task has a stop source of its own.
SrcOwned == Bridge # "sameToken"

(*--algorithm Task {
  variables
    inlineSched \in Scheds,  \* the start scheduler is the inline scheduler
    childAlone \in Alone,    \* the child may complete without a stop request

    \* The receiver's stop state, as far as the task is concerned.
    outerRequested = FALSE,
    bridge = "none",         \* the callback on the receiver's token: "none",
                             \* "registered", "invoked", "inline", "reset"
    bridgeRunning = None,    \* the thread executing that callback

    \* The operation state, the coroutine frame and the handle.
    stateAlive = TRUE,
    stateDying = FALSE,      \* some thread has begun to destroy the state
    frameAlive = TRUE,
    frameDestroys = 0,       \* calls of handle.destroy()
    handleSet = TRUE,

    \* The stop source that the child sees. With "sameToken" it is the
    \* receiver's and is never destroyed.
    srcAlive = TRUE,
    innerRequested = FALSE,
    innerNotifier = None,    \* the thread whose request_stop made the request
    innerDestroyed = FALSE,  \* destroyed by a callback on the notifying thread

    \* The child.
    child = "idle",          \* "idle", "started", "claimed"
    childCb = "none",        \* "none", "registered", "invoked", "removed"
    childCbRunning = None,
    result = "none",         \* how the child completed
    hopPending = FALSE,      \* the resumption is queued on the scheduler

    \* History.
    outcome = "none",        \* how the task is about to complete
    completions = << >>,     \* the receiver's completions
    uaf = FALSE;             \* something was used after it was destroyed

  define {
    SrcOk == ~SrcOwned \/ srcAlive
  }

  \* A use of something that must still exist.
  macro Touch(ok) {
    if (~ok) { uaf := TRUE };
  }

  \* The destructor of the task's stop source.
  macro DestroySrc(me) {
    if (SrcOwned) {
      if (SyncDestructor /\ innerNotifier = me) {
        innerDestroyed := TRUE;
        srcAlive := FALSE;
      } else {
        await ~SyncDestructor \/ innerNotifier = None;
        srcAlive := FALSE;
      };
    };
  }

  \* request_stop() on the source that the child sees.
  procedure InnerRequestStop() {
    irs1: Touch(SrcOk);
          if (innerRequested) {
            return;
          } else {
            innerRequested := TRUE;
            innerNotifier := self;
          };
    irs2: if (SyncDestructor /\ innerDestroyed) {
            \* A callback destroyed the source. Do not touch it again.
            innerNotifier := None;
            return;
          } else {
            Touch(SrcOk);
            if (childCb = "registered") {
              childCb := "invoked";
              childCbRunning := self;
            } else {
              innerNotifier := None;
              return;
            };
          };
    irs3: call ChildStopCallback();
    irs4: childCbRunning := None;
          goto irs2;
  }

  \* The child's stop callback. If the child has not completed yet, it
  \* completes now, with stopped, on this thread.
  procedure ChildStopCallback() {
    csc1: if (child = "started") {
            child := "claimed";
            result := "stopped";
            call ChildFinish();
          };
    csc2: return;
  }

  \* A child that has decided how it completes: deregister its stop
  \* callback, then complete. With the inline scheduler that resumes the
  \* coroutine here. Otherwise the resumption goes to the scheduler.
  procedure ChildFinish() {
    cf1: if (childCb # "none") {
           Touch(SrcOk);
           if (childCb = "registered") { childCb := "removed" };
         };
    cf2: \* Deregistration waits for a callback running on another thread.
         await childCbRunning \in {None, self};
    cf3: if (inlineSched) {
           call Resume();
         } else {
           hopPending := TRUE;
         };
    cf4: return;
  }

  \* The coroutine is resumed after the child has completed. A stopped child
  \* makes the awaitable call unhandled_stopped. Otherwise the coroutine
  \* runs to its end, with a value or an error.
  procedure Resume() {
    rs1: Touch(frameAlive);
         if (result = "stopped") {
           outcome := "stopped";
         } else {
           with (k \in {"value", "error"}) { outcome := k };
         };
    rs2: call Complete();
    rs3: return;
  }

  \* A completion of the task: destroy the frame, then call the receiver.
  procedure Complete() {
    c1: Touch(stateAlive);
        if (ResetFirst /\ bridge = "registered") { bridge := "reset" };
    c2: \* Deregistration waits for a callback running on another thread.
        await ~ResetFirst \/ bridgeRunning \in {None, self};
    c3: \* st.handle.destroy()
        Touch(stateAlive);
        frameDestroys := frameDestroys + 1;
        frameAlive := FALSE;
        if (NullsHandle) { handleSet := FALSE };
        if (SourceIn = "frame") { DestroySrc(self) };
    c4: \* Call the receiver's completion function.
        Touch(stateAlive);
        completions := Append(completions, outcome);
    c5: \* The receiver may destroy the operation state before its completion
        \* function returns.
        either {
          await ~stateDying;
          stateDying := TRUE;
          call DestroyState();
        } or {
          skip;
        };
    c6: return;
  }

  \* The destructor of the operation state. A stop callback that is still
  \* registered goes first, then the source, if it lives here. Then
  \* "if (handle) handle.destroy()".
  procedure DestroyState() {
    ds1: if (bridge = "registered") { bridge := "reset" };
    ds2: await bridgeRunning \in {None, self};
    ds3: stateAlive := FALSE;
         if (handleSet) {
           frameDestroys := frameDestroys + 1;
           frameAlive := FALSE;
         };
         if (SourceIn = "state") { DestroySrc(self) };
         return;
  }

  \* The coroutine awaits the child: connect it, then start it.
  procedure StartChild() {
    st1: child := "started";
         either {
           \* The child registers a stop callback.
           Touch(frameAlive /\ SrcOk);
           if (innerRequested) {
             childCb := "invoked";
             childCbRunning := self;
           } else {
             childCb := "registered";
           };
         } or {
           \* A child that ignores stop requests has to complete by itself.
           await childAlone;
           Touch(frameAlive);
         };
    st2: if (childCb = "invoked" /\ childCbRunning = self) {
           \* Stop was already requested, so the constructor runs the callback.
           call ChildStopCallback();
         };
    st3: if (childCb = "invoked" /\ childCbRunning = self) {
           childCbRunning := None;
         };
    st4: \* The child may complete before start returns.
         either {
           await child = "started";
           child := "claimed";
           with (r \in {"value", "error", "stopped"}) { result := r };
           call ChildFinish();
         } or {
           skip;
         };
    st5: return;
  }

  \* start(op)
  fair process (main = Main) {
    m1: Touch(stateAlive);
        if (Bridge = "callback") {
          if (outerRequested) {
            bridge := "inline";
            bridgeRunning := Main;
            call InnerRequestStop();
          } else {
            bridge := "registered";
            goto m3;
          };
        } else {
          if (Bridge = "snapshot") { innerRequested := outerRequested };
          goto m3;
        };
    m2: bridgeRunning := None;
    m3: \* handle.resume()
        either {
          call StartChild();
          goto m5;
        } or {
          with (k \in {"value", "error"}) { outcome := k };
        };
    m4: call Complete();
    m5: skip;
  }

  \* A stop request on the receiver's stop source, or none at all.
  fair process (stopper = Stopper) {
    s1: either {
          outerRequested := TRUE;
          if (Bridge = "sameToken") {
            skip;
          } else if (bridge = "registered") {
            bridge := "invoked";
            bridgeRunning := Stopper;
          } else {
            goto s4;
          };
        } or {
          goto s4;
        };
    s2: call InnerRequestStop();
    s3: if (Bridge # "sameToken") { bridgeRunning := None };
    s4: skip;
  }

  \* The child completes on another thread.
  fair process (worker = Worker) {
    w1: either {
          await childAlone /\ child = "started";
          child := "claimed";
          with (r \in {"value", "error", "stopped"}) { result := r };
        } or {
          await child = "claimed" \/ completions # << >>;
          goto w3;
        };
    w2: call ChildFinish();
    w3: skip;
  }

  \* The start scheduler resumes the coroutine.
  fair process (sched = Sched) {
    h1: await hopPending \/ completions # << >>;
        if (hopPending) {
          hopPending := FALSE;
          call Resume();
        };
    h2: skip;
  }

  \* Some other thread destroys the operation state after completion.
  fair process (env = Env) {
    e1: await completions # << >>;
        if (~stateDying) {
          stateDying := TRUE;
          call DestroyState();
        };
    e2: skip;
  }
} *)
\* BEGIN TRANSLATION
VARIABLES pc, inlineSched, childAlone, outerRequested, bridge, bridgeRunning, 
          stateAlive, stateDying, frameAlive, frameDestroys, handleSet, 
          srcAlive, innerRequested, innerNotifier, innerDestroyed, child, 
          childCb, childCbRunning, result, hopPending, outcome, completions, 
          uaf, stack

(* define statement *)
SrcOk == ~SrcOwned \/ srcAlive


vars == << pc, inlineSched, childAlone, outerRequested, bridge, bridgeRunning, 
           stateAlive, stateDying, frameAlive, frameDestroys, handleSet, 
           srcAlive, innerRequested, innerNotifier, innerDestroyed, child, 
           childCb, childCbRunning, result, hopPending, outcome, completions, 
           uaf, stack >>

ProcSet == {Main} \cup {Stopper} \cup {Worker} \cup {Sched} \cup {Env}

Init == (* Global variables *)
        /\ inlineSched \in Scheds
        /\ childAlone \in Alone
        /\ outerRequested = FALSE
        /\ bridge = "none"
        /\ bridgeRunning = None
        /\ stateAlive = TRUE
        /\ stateDying = FALSE
        /\ frameAlive = TRUE
        /\ frameDestroys = 0
        /\ handleSet = TRUE
        /\ srcAlive = TRUE
        /\ innerRequested = FALSE
        /\ innerNotifier = None
        /\ innerDestroyed = FALSE
        /\ child = "idle"
        /\ childCb = "none"
        /\ childCbRunning = None
        /\ result = "none"
        /\ hopPending = FALSE
        /\ outcome = "none"
        /\ completions = << >>
        /\ uaf = FALSE
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = Main -> "m1"
                                        [] self = Stopper -> "s1"
                                        [] self = Worker -> "w1"
                                        [] self = Sched -> "h1"
                                        [] self = Env -> "e1"]

irs1(self) == /\ pc[self] = "irs1"
              /\ IF ~SrcOk
                    THEN /\ uaf' = TRUE
                    ELSE /\ TRUE
                         /\ uaf' = uaf
              /\ IF innerRequested
                    THEN /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                         /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                         /\ UNCHANGED << innerRequested, innerNotifier >>
                    ELSE /\ innerRequested' = TRUE
                         /\ innerNotifier' = self
                         /\ pc' = [pc EXCEPT ![self] = "irs2"]
                         /\ stack' = stack
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerDestroyed, child, childCb, childCbRunning, 
                              result, hopPending, outcome, completions >>

irs2(self) == /\ pc[self] = "irs2"
              /\ IF SyncDestructor /\ innerDestroyed
                    THEN /\ innerNotifier' = None
                         /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                         /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                         /\ UNCHANGED << childCb, childCbRunning, uaf >>
                    ELSE /\ IF ~SrcOk
                               THEN /\ uaf' = TRUE
                               ELSE /\ TRUE
                                    /\ uaf' = uaf
                         /\ IF childCb = "registered"
                               THEN /\ childCb' = "invoked"
                                    /\ childCbRunning' = self
                                    /\ pc' = [pc EXCEPT ![self] = "irs3"]
                                    /\ UNCHANGED << innerNotifier, stack >>
                               ELSE /\ innerNotifier' = None
                                    /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                    /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                                    /\ UNCHANGED << childCb, childCbRunning >>
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerRequested, innerDestroyed, child, result, 
                              hopPending, outcome, completions >>

irs3(self) == /\ pc[self] = "irs3"
              /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildStopCallback",
                                                       pc        |->  "irs4" ] >>
                                                   \o stack[self]]
              /\ pc' = [pc EXCEPT ![self] = "csc1"]
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerRequested, innerNotifier, innerDestroyed, 
                              child, childCb, childCbRunning, result, 
                              hopPending, outcome, completions, uaf >>

irs4(self) == /\ pc[self] = "irs4"
              /\ childCbRunning' = None
              /\ pc' = [pc EXCEPT ![self] = "irs2"]
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerRequested, innerNotifier, innerDestroyed, 
                              child, childCb, result, hopPending, outcome, 
                              completions, uaf, stack >>

InnerRequestStop(self) == irs1(self) \/ irs2(self) \/ irs3(self)
                             \/ irs4(self)

csc1(self) == /\ pc[self] = "csc1"
              /\ IF child = "started"
                    THEN /\ child' = "claimed"
                         /\ result' = "stopped"
                         /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                                  pc        |->  "csc2" ] >>
                                                              \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "cf1"]
                    ELSE /\ pc' = [pc EXCEPT ![self] = "csc2"]
                         /\ UNCHANGED << child, result, stack >>
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerRequested, innerNotifier, innerDestroyed, 
                              childCb, childCbRunning, hopPending, outcome, 
                              completions, uaf >>

csc2(self) == /\ pc[self] = "csc2"
              /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
              /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
              /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                              bridgeRunning, stateAlive, stateDying, 
                              frameAlive, frameDestroys, handleSet, srcAlive, 
                              innerRequested, innerNotifier, innerDestroyed, 
                              child, childCb, childCbRunning, result, 
                              hopPending, outcome, completions, uaf >>

ChildStopCallback(self) == csc1(self) \/ csc2(self)

cf1(self) == /\ pc[self] = "cf1"
             /\ IF childCb # "none"
                   THEN /\ IF ~SrcOk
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
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCbRunning, result, hopPending, 
                             outcome, completions, stack >>

cf2(self) == /\ pc[self] = "cf2"
             /\ childCbRunning \in {None, self}
             /\ pc' = [pc EXCEPT ![self] = "cf3"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf, stack >>

cf3(self) == /\ pc[self] = "cf3"
             /\ IF inlineSched
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Resume",
                                                                 pc        |->  "cf4" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "rs1"]
                        /\ UNCHANGED hopPending
                   ELSE /\ hopPending' = TRUE
                        /\ pc' = [pc EXCEPT ![self] = "cf4"]
                        /\ stack' = stack
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, outcome, 
                             completions, uaf >>

cf4(self) == /\ pc[self] = "cf4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf >>

ChildFinish(self) == cf1(self) \/ cf2(self) \/ cf3(self) \/ cf4(self)

rs1(self) == /\ pc[self] = "rs1"
             /\ IF ~frameAlive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF result = "stopped"
                   THEN /\ outcome' = "stopped"
                   ELSE /\ \E k \in {"value", "error"}:
                             outcome' = k
             /\ pc' = [pc EXCEPT ![self] = "rs2"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, completions, stack >>

rs2(self) == /\ pc[self] = "rs2"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Complete",
                                                      pc        |->  "rs3" ] >>
                                                  \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "c1"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf >>

rs3(self) == /\ pc[self] = "rs3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf >>

Resume(self) == rs1(self) \/ rs2(self) \/ rs3(self)

c1(self) == /\ pc[self] = "c1"
            /\ IF ~stateAlive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ IF ResetFirst /\ bridge = "registered"
                  THEN /\ bridge' = "reset"
                  ELSE /\ TRUE
                       /\ UNCHANGED bridge
            /\ pc' = [pc EXCEPT ![self] = "c2"]
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, 
                            bridgeRunning, stateAlive, stateDying, frameAlive, 
                            frameDestroys, handleSet, srcAlive, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, result, hopPending, outcome, 
                            completions, stack >>

c2(self) == /\ pc[self] = "c2"
            /\ ~ResetFirst \/ bridgeRunning \in {None, self}
            /\ pc' = [pc EXCEPT ![self] = "c3"]
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                            bridgeRunning, stateAlive, stateDying, frameAlive, 
                            frameDestroys, handleSet, srcAlive, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, result, hopPending, outcome, 
                            completions, uaf, stack >>

c3(self) == /\ pc[self] = "c3"
            /\ IF ~stateAlive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ frameDestroys' = frameDestroys + 1
            /\ frameAlive' = FALSE
            /\ IF NullsHandle
                  THEN /\ handleSet' = FALSE
                  ELSE /\ TRUE
                       /\ UNCHANGED handleSet
            /\ IF SourceIn = "frame"
                  THEN /\ IF SrcOwned
                             THEN /\ IF SyncDestructor /\ innerNotifier = self
                                        THEN /\ innerDestroyed' = TRUE
                                             /\ srcAlive' = FALSE
                                        ELSE /\ ~SyncDestructor \/ innerNotifier = None
                                             /\ srcAlive' = FALSE
                                             /\ UNCHANGED innerDestroyed
                             ELSE /\ TRUE
                                  /\ UNCHANGED << srcAlive, innerDestroyed >>
                  ELSE /\ TRUE
                       /\ UNCHANGED << srcAlive, innerDestroyed >>
            /\ pc' = [pc EXCEPT ![self] = "c4"]
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                            bridgeRunning, stateAlive, stateDying, 
                            innerRequested, innerNotifier, child, childCb, 
                            childCbRunning, result, hopPending, outcome, 
                            completions, stack >>

c4(self) == /\ pc[self] = "c4"
            /\ IF ~stateAlive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ completions' = Append(completions, outcome)
            /\ pc' = [pc EXCEPT ![self] = "c5"]
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                            bridgeRunning, stateAlive, stateDying, frameAlive, 
                            frameDestroys, handleSet, srcAlive, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, result, hopPending, outcome, stack >>

c5(self) == /\ pc[self] = "c5"
            /\ \/ /\ ~stateDying
                  /\ stateDying' = TRUE
                  /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "DestroyState",
                                                           pc        |->  "c6" ] >>
                                                       \o stack[self]]
                  /\ pc' = [pc EXCEPT ![self] = "ds1"]
               \/ /\ TRUE
                  /\ pc' = [pc EXCEPT ![self] = "c6"]
                  /\ UNCHANGED <<stateDying, stack>>
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                            bridgeRunning, stateAlive, frameAlive, 
                            frameDestroys, handleSet, srcAlive, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, result, hopPending, outcome, 
                            completions, uaf >>

c6(self) == /\ pc[self] = "c6"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                            bridgeRunning, stateAlive, stateDying, frameAlive, 
                            frameDestroys, handleSet, srcAlive, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, result, hopPending, outcome, 
                            completions, uaf >>

Complete(self) == c1(self) \/ c2(self) \/ c3(self) \/ c4(self) \/ c5(self)
                     \/ c6(self)

ds1(self) == /\ pc[self] = "ds1"
             /\ IF bridge = "registered"
                   THEN /\ bridge' = "reset"
                   ELSE /\ TRUE
                        /\ UNCHANGED bridge
             /\ pc' = [pc EXCEPT ![self] = "ds2"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf, stack >>

ds2(self) == /\ pc[self] = "ds2"
             /\ bridgeRunning \in {None, self}
             /\ pc' = [pc EXCEPT ![self] = "ds3"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf, stack >>

ds3(self) == /\ pc[self] = "ds3"
             /\ stateAlive' = FALSE
             /\ IF handleSet
                   THEN /\ frameDestroys' = frameDestroys + 1
                        /\ frameAlive' = FALSE
                   ELSE /\ TRUE
                        /\ UNCHANGED << frameAlive, frameDestroys >>
             /\ IF SourceIn = "state"
                   THEN /\ IF SrcOwned
                              THEN /\ IF SyncDestructor /\ innerNotifier = self
                                         THEN /\ innerDestroyed' = TRUE
                                              /\ srcAlive' = FALSE
                                         ELSE /\ ~SyncDestructor \/ innerNotifier = None
                                              /\ srcAlive' = FALSE
                                              /\ UNCHANGED innerDestroyed
                              ELSE /\ TRUE
                                   /\ UNCHANGED << srcAlive, innerDestroyed >>
                   ELSE /\ TRUE
                        /\ UNCHANGED << srcAlive, innerDestroyed >>
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateDying, handleSet, 
                             innerRequested, innerNotifier, child, childCb, 
                             childCbRunning, result, hopPending, outcome, 
                             completions, uaf >>

DestroyState(self) == ds1(self) \/ ds2(self) \/ ds3(self)

st1(self) == /\ pc[self] = "st1"
             /\ child' = "started"
             /\ \/ /\ IF ~(frameAlive /\ SrcOk)
                         THEN /\ uaf' = TRUE
                         ELSE /\ TRUE
                              /\ uaf' = uaf
                   /\ IF innerRequested
                         THEN /\ childCb' = "invoked"
                              /\ childCbRunning' = self
                         ELSE /\ childCb' = "registered"
                              /\ UNCHANGED childCbRunning
                \/ /\ childAlone
                   /\ IF ~frameAlive
                         THEN /\ uaf' = TRUE
                         ELSE /\ TRUE
                              /\ uaf' = uaf
                   /\ UNCHANGED <<childCb, childCbRunning>>
             /\ pc' = [pc EXCEPT ![self] = "st2"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             result, hopPending, outcome, completions, stack >>

st2(self) == /\ pc[self] = "st2"
             /\ IF childCb = "invoked" /\ childCbRunning = self
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildStopCallback",
                                                                 pc        |->  "st3" ] >>
                                                             \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "csc1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "st3"]
                        /\ stack' = stack
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf >>

st3(self) == /\ pc[self] = "st3"
             /\ IF childCb = "invoked" /\ childCbRunning = self
                   THEN /\ childCbRunning' = None
                   ELSE /\ TRUE
                        /\ UNCHANGED childCbRunning
             /\ pc' = [pc EXCEPT ![self] = "st4"]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, result, hopPending, outcome, 
                             completions, uaf, stack >>

st4(self) == /\ pc[self] = "st4"
             /\ \/ /\ child = "started"
                   /\ child' = "claimed"
                   /\ \E r \in {"value", "error", "stopped"}:
                        result' = r
                   /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                            pc        |->  "st5" ] >>
                                                        \o stack[self]]
                   /\ pc' = [pc EXCEPT ![self] = "cf1"]
                \/ /\ TRUE
                   /\ pc' = [pc EXCEPT ![self] = "st5"]
                   /\ UNCHANGED <<child, result, stack>>
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             childCb, childCbRunning, hopPending, outcome, 
                             completions, uaf >>

st5(self) == /\ pc[self] = "st5"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                             bridgeRunning, stateAlive, stateDying, frameAlive, 
                             frameDestroys, handleSet, srcAlive, 
                             innerRequested, innerNotifier, innerDestroyed, 
                             child, childCb, childCbRunning, result, 
                             hopPending, outcome, completions, uaf >>

StartChild(self) == st1(self) \/ st2(self) \/ st3(self) \/ st4(self)
                       \/ st5(self)

m1 == /\ pc[Main] = "m1"
      /\ IF ~stateAlive
            THEN /\ uaf' = TRUE
            ELSE /\ TRUE
                 /\ uaf' = uaf
      /\ IF Bridge = "callback"
            THEN /\ IF outerRequested
                       THEN /\ bridge' = "inline"
                            /\ bridgeRunning' = Main
                            /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "InnerRequestStop",
                                                                     pc        |->  "m2" ] >>
                                                                 \o stack[Main]]
                            /\ pc' = [pc EXCEPT ![Main] = "irs1"]
                       ELSE /\ bridge' = "registered"
                            /\ pc' = [pc EXCEPT ![Main] = "m3"]
                            /\ UNCHANGED << bridgeRunning, stack >>
                 /\ UNCHANGED innerRequested
            ELSE /\ IF Bridge = "snapshot"
                       THEN /\ innerRequested' = outerRequested
                       ELSE /\ TRUE
                            /\ UNCHANGED innerRequested
                 /\ pc' = [pc EXCEPT ![Main] = "m3"]
                 /\ UNCHANGED << bridge, bridgeRunning, stack >>
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, stateAlive, 
                      stateDying, frameAlive, frameDestroys, handleSet, 
                      srcAlive, innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions >>

m2 == /\ pc[Main] = "m2"
      /\ bridgeRunning' = None
      /\ pc' = [pc EXCEPT ![Main] = "m3"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      stateAlive, stateDying, frameAlive, frameDestroys, 
                      handleSet, srcAlive, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, result, 
                      hopPending, outcome, completions, uaf, stack >>

m3 == /\ pc[Main] = "m3"
      /\ \/ /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "StartChild",
                                                     pc        |->  "m5" ] >>
                                                 \o stack[Main]]
            /\ pc' = [pc EXCEPT ![Main] = "st1"]
            /\ UNCHANGED outcome
         \/ /\ \E k \in {"value", "error"}:
                 outcome' = k
            /\ pc' = [pc EXCEPT ![Main] = "m4"]
            /\ stack' = stack
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, completions, uaf >>

m4 == /\ pc[Main] = "m4"
      /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "Complete",
                                               pc        |->  "m5" ] >>
                                           \o stack[Main]]
      /\ pc' = [pc EXCEPT ![Main] = "c1"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf >>

m5 == /\ pc[Main] = "m5"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Main] = "Done"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf, stack >>

main == m1 \/ m2 \/ m3 \/ m4 \/ m5

s1 == /\ pc[Stopper] = "s1"
      /\ \/ /\ outerRequested' = TRUE
            /\ IF Bridge = "sameToken"
                  THEN /\ TRUE
                       /\ pc' = [pc EXCEPT ![Stopper] = "s2"]
                       /\ UNCHANGED << bridge, bridgeRunning >>
                  ELSE /\ IF bridge = "registered"
                             THEN /\ bridge' = "invoked"
                                  /\ bridgeRunning' = Stopper
                                  /\ pc' = [pc EXCEPT ![Stopper] = "s2"]
                             ELSE /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
                                  /\ UNCHANGED << bridge, bridgeRunning >>
         \/ /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
            /\ UNCHANGED <<outerRequested, bridge, bridgeRunning>>
      /\ UNCHANGED << inlineSched, childAlone, stateAlive, stateDying, 
                      frameAlive, frameDestroys, handleSet, srcAlive, 
                      innerRequested, innerNotifier, innerDestroyed, child, 
                      childCb, childCbRunning, result, hopPending, outcome, 
                      completions, uaf, stack >>

s2 == /\ pc[Stopper] = "s2"
      /\ stack' = [stack EXCEPT ![Stopper] = << [ procedure |->  "InnerRequestStop",
                                                  pc        |->  "s3" ] >>
                                              \o stack[Stopper]]
      /\ pc' = [pc EXCEPT ![Stopper] = "irs1"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf >>

s3 == /\ pc[Stopper] = "s3"
      /\ IF Bridge # "sameToken"
            THEN /\ bridgeRunning' = None
            ELSE /\ TRUE
                 /\ UNCHANGED bridgeRunning
      /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      stateAlive, stateDying, frameAlive, frameDestroys, 
                      handleSet, srcAlive, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, result, 
                      hopPending, outcome, completions, uaf, stack >>

s4 == /\ pc[Stopper] = "s4"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Stopper] = "Done"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf, stack >>

stopper == s1 \/ s2 \/ s3 \/ s4

w1 == /\ pc[Worker] = "w1"
      /\ \/ /\ childAlone /\ child = "started"
            /\ child' = "claimed"
            /\ \E r \in {"value", "error", "stopped"}:
                 result' = r
            /\ pc' = [pc EXCEPT ![Worker] = "w2"]
         \/ /\ child = "claimed" \/ completions # << >>
            /\ pc' = [pc EXCEPT ![Worker] = "w3"]
            /\ UNCHANGED <<child, result>>
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, childCb, childCbRunning, 
                      hopPending, outcome, completions, uaf, stack >>

w2 == /\ pc[Worker] = "w2"
      /\ stack' = [stack EXCEPT ![Worker] = << [ procedure |->  "ChildFinish",
                                                 pc        |->  "w3" ] >>
                                             \o stack[Worker]]
      /\ pc' = [pc EXCEPT ![Worker] = "cf1"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf >>

w3 == /\ pc[Worker] = "w3"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Worker] = "Done"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf, stack >>

worker == w1 \/ w2 \/ w3

h1 == /\ pc[Sched] = "h1"
      /\ hopPending \/ completions # << >>
      /\ IF hopPending
            THEN /\ hopPending' = FALSE
                 /\ stack' = [stack EXCEPT ![Sched] = << [ procedure |->  "Resume",
                                                           pc        |->  "h2" ] >>
                                                       \o stack[Sched]]
                 /\ pc' = [pc EXCEPT ![Sched] = "rs1"]
            ELSE /\ pc' = [pc EXCEPT ![Sched] = "h2"]
                 /\ UNCHANGED << hopPending, stack >>
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, outcome, completions, uaf >>

h2 == /\ pc[Sched] = "h2"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Sched] = "Done"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf, stack >>

sched == h1 \/ h2

e1 == /\ pc[Env] = "e1"
      /\ completions # << >>
      /\ IF ~stateDying
            THEN /\ stateDying' = TRUE
                 /\ stack' = [stack EXCEPT ![Env] = << [ procedure |->  "DestroyState",
                                                         pc        |->  "e2" ] >>
                                                     \o stack[Env]]
                 /\ pc' = [pc EXCEPT ![Env] = "ds1"]
            ELSE /\ pc' = [pc EXCEPT ![Env] = "e2"]
                 /\ UNCHANGED << stateDying, stack >>
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, frameAlive, frameDestroys, 
                      handleSet, srcAlive, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, result, 
                      hopPending, outcome, completions, uaf >>

e2 == /\ pc[Env] = "e2"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Env] = "Done"]
      /\ UNCHANGED << inlineSched, childAlone, outerRequested, bridge, 
                      bridgeRunning, stateAlive, stateDying, frameAlive, 
                      frameDestroys, handleSet, srcAlive, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, result, hopPending, outcome, completions, 
                      uaf, stack >>

env == e1 \/ e2

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == main \/ stopper \/ worker \/ sched \/ env
           \/ (\E self \in ProcSet:  \/ InnerRequestStop(self)
                                     \/ ChildStopCallback(self)
                                     \/ ChildFinish(self) \/ Resume(self)
                                     \/ Complete(self) \/ DestroyState(self)
                                     \/ StartChild(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(main)
           /\ WF_vars(InnerRequestStop(Main))
           /\ WF_vars(StartChild(Main))
           /\ WF_vars(Complete(Main))
           /\ WF_vars(ChildStopCallback(Main))
           /\ WF_vars(ChildFinish(Main))
           /\ WF_vars(Resume(Main))
           /\ WF_vars(DestroyState(Main))
        /\ /\ WF_vars(stopper)
           /\ WF_vars(InnerRequestStop(Stopper))
           /\ WF_vars(ChildStopCallback(Stopper))
           /\ WF_vars(ChildFinish(Stopper))
           /\ WF_vars(Resume(Stopper))
           /\ WF_vars(Complete(Stopper))
           /\ WF_vars(DestroyState(Stopper))
        /\ /\ WF_vars(worker)
           /\ WF_vars(ChildFinish(Worker))
           /\ WF_vars(Resume(Worker))
           /\ WF_vars(Complete(Worker))
           /\ WF_vars(DestroyState(Worker))
        /\ /\ WF_vars(sched)
           /\ WF_vars(Resume(Sched))
           /\ WF_vars(Complete(Sched))
           /\ WF_vars(DestroyState(Sched))
        /\ WF_vars(env) /\ WF_vars(DestroyState(Env))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

Procs == {Main, Stopper, Worker, Sched, Env}

TypeOK ==
  /\ bridge \in {"none", "registered", "invoked", "inline", "reset"}
  /\ child \in {"idle", "started", "claimed"}
  /\ childCb \in {"none", "registered", "invoked", "removed"}
  /\ result \in {"none", "value", "error", "stopped"}
  /\ frameDestroys \in 0..2

\* The receiver is completed at most once.
AtMostOnce == Len(completions) <= 1

\* The coroutine frame is destroyed at most once.
FrameOnce == frameDestroys <= 1

\* Nothing is used after it has been destroyed.
NoUseAfterDestroy == ~uaf

\* A stopped child stops the task.
StoppedMeansStopped ==
  (completions # << >> /\ result = "stopped") => completions[1] = "stopped"

AllDone == \A p \in Procs : pc[p] = "Done"

\* The task completes and every thread returns, provided the child
\* completes by itself or a stop is requested.
Finishes == (childAlone \/ outerRequested) ~> AllDone

\* The receiver is completed.
Completes == (childAlone \/ outerRequested) ~> (completions # << >>)
=============================================================================
