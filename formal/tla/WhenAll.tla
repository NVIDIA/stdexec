------------------------------ MODULE WhenAll ------------------------------
(***************************************************************************)
(* Exactly-once completion of when_all under cancellation                  *)
(* ([exec.when.all]).                                                      *)
(*                                                                         *)
(* This follows the exposition-only code of the draft: the state's count,  *)
(* disp, stop_src and on_stop members, the start and complete members of   *)
(* impls-for<when_all_t>, and state-type's arrive and complete.            *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Main      calls start: registers on_stop, then starts each child.     *)
(*   Stopper   may request stop on the receiver's stop source.             *)
(*   a child   each child has a thread that may complete it later.         *)
(*   Env       may destroy the operation state once the receiver has been  *)
(*             completed. The completing thread may also do so, before the *)
(*             receiver's completion function returns.                     *)
(*                                                                         *)
(* A child is any conforming operation. Once started it completes exactly  *)
(* once, with a value, an error or stopped. It may complete in start, on   *)
(* its own thread, or in a stop callback it registered with stop_src's     *)
(* token. It deregisters that callback before it completes.                *)
(*                                                                         *)
(* The receiver's stop state is reduced to what on_stop needs. The         *)
(* protocol itself is in StopToken.tla.                                    *)
(*                                                                         *)
(* The operation state may be destroyed as soon as the receiver's          *)
(* completion function has been called. Any later use of the state's       *)
(* members sets uaf.                                                       *)
(*                                                                         *)
(* The hazard is the one reported in cplusplus/sender-receiver#300: a stop  *)
(* request on the receiver's token runs on-stop-request, which calls       *)
(* stop_src.request_stop(), which runs a child's stop callback, in which   *)
(* the last child completes. when_all then completes its receiver, the     *)
(* state is destroyed, and request_stop is still executing on stop_src.    *)
(*                                                                         *)
(* Fix chooses a remedy:                                                   *)
(*                                                                         *)
(*   "none"          The draft as written. It says nothing about the       *)
(*                   destructor of inplace_stop_source, so request_stop    *)
(*                   goes on to use a destroyed object.                    *)
(*   "destructor"    The destructor of stop_src cooperates. On the thread  *)
(*                   that is executing request_stop it tells request_stop  *)
(*                   not to touch the object again. On any other thread it *)
(*                   waits for request_stop to return.                     *)
(*   "count"         on-stop-request counts as one more child: it adds one *)
(*                   to count, calls request_stop, then arrives.           *)
(*   "guardedCount"  The remedy outlined in #300. The same, except that    *)
(*                   on-stop-request returns at once if count was zero:    *)
(*                   "if (count++ == 0) return;".                          *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  Children,        \* the child operations; also the ids of their threads
  Main, Stopper, Env,
  None,
  Fix              \* see above

ASSUME
  /\ {Main, Stopper, Env, None} \cap Children = {}
  /\ Cardinality({Main, Stopper, Env, None}) = 4
  /\ Children # {}
  /\ Fix \in {"none", "destructor", "count", "guardedCount"}

SyncDestructor == Fix = "destructor"
Counts == Fix \in {"count", "guardedCount"}

(*--algorithm WhenAll {
  variables
    \* The receiver's stop state, as far as on_stop is concerned.
    outerRequested = FALSE,
    onStop = "empty",        \* "empty", "registered", "invoked", "inline",
                             \* "reset"
    onStopRunning = None,    \* the thread executing on-stop-request

    \* The operation state.
    alive = TRUE,
    count = Cardinality(Children),
    disp = "started",        \* "started", "error", "stopped"
    errorStored = FALSE,

    \* stop_src.
    innerRequested = FALSE,
    innerNotifier = None,    \* the thread whose request_stop made the request
    innerDestroyed = FALSE,  \* destroyed by a callback on the notifying thread

    \* The children.
    child = [c \in Children |-> "idle"],      \* "idle", "started", "claimed"
    childCb = [c \in Children |-> "none"],    \* "none", "registered",
                                              \* "invoked", "removed"
    childCbRunning = [c \in Children |-> None],
    toStart = Children,

    \* History.
    result = [c \in Children |-> "none"],     \* how each child completed
    completions = << >>,                      \* the receiver's completions
    uaf = FALSE;                              \* a member was used after
                                              \* the state was destroyed

  \* A use of a member of the operation state.
  macro Touch() {
    if (~alive) { uaf := TRUE };
  }

  \* Destroy the operation state, and stop_src with it.
  macro DestroyOp(me) {
    if (SyncDestructor /\ innerNotifier = me) {
      innerDestroyed := TRUE;
      alive := FALSE;
    } else {
      await ~SyncDestructor \/ innerNotifier = None;
      alive := FALSE;
    };
  }

  \* stop_src.request_stop()
  procedure InnerRequestStop()
    variable k = None;
  {
    irs1: Touch();
          if (innerRequested) {
            return;
          } else {
            innerRequested := TRUE;
            innerNotifier := self;
          };
    irs2: if (SyncDestructor /\ innerDestroyed) {
            \* A callback destroyed stop_src. Do not touch it again.
            innerNotifier := None;
            return;
          } else {
            \* Look for the next registered callback.
            Touch();
            if (\E c \in Children : childCb[c] = "registered") {
              with (c \in {x \in Children : childCb[x] = "registered"}) {
                childCb[c] := "invoked";
                childCbRunning[c] := self;
                k := c;
              };
            } else {
              innerNotifier := None;
              return;
            };
          };
    irs3: call ChildStopCallback(k);
    irs4: childCbRunning[k] := None;
          goto irs2;
  }

  \* A child's stop callback. If the child has not completed yet, it
  \* completes now, with stopped, on this thread.
  procedure ChildStopCallback(cc) {
    csc1: if (child[cc] = "started") {
            child[cc] := "claimed";
            result[cc] := "stopped";
            call ChildFinish(cc);
          };
    csc2: return;
  }

  \* A child that has decided how it completes: deregister its stop callback,
  \* then complete the receiver that when_all gave it.
  procedure ChildFinish(fc) {
    cf1: if (childCb[fc] # "none") {
           Touch();
           if (childCb[fc] = "registered") { childCb[fc] := "removed" };
         };
    cf2: \* Deregistration waits for a callback running on another thread.
         await childCbRunning[fc] \in {None, self};
    cf3: call WhenAllComplete(result[fc]);
    cf4: return;
  }

  \* impls-for<when_all_t>::complete, then state-type::arrive.
  procedure WhenAllComplete(kind)
    variable old = "none";
  {
    wa1: Touch();
         old := disp;
         if (kind = "error") {
           disp := "error";                       \* disp.exchange(error)
         } else if (kind = "stopped" /\ disp = "started") {
           disp := "stopped";                     \* compare_exchange_strong
         };
    wa2: if (  (kind = "error" /\ old # "error")
            \/ (kind = "stopped" /\ old = "started")) {
           call InnerRequestStop();
         };
    wa3: Touch();
         if (kind = "error" /\ old # "error") {
           errorStored := TRUE;                   \* TRY-EMPLACE-ERROR
         };
    wa4: call Arrive();
    wa5: return;
  }

  \* state-type::arrive: if (0 == --count) complete(rcvr);
  procedure Arrive() {
    ar1: Touch();
         if (count = 1) {
           count := 0;
           call Complete();
         } else {
           count := count - 1;
         };
    ar2: return;
  }

  \* on-stop-request: the callback registered with the receiver's stop token.
  procedure OnStopRequest() {
    osq1: if (Counts) {
            Touch();
            if (Fix = "guardedCount" /\ count = 0) {
              \* if (count++ == 0) return;
              \* when_all is already completing on another thread.
              count := 1;
              return;
            } else {
              count := count + 1;
            };
          };
    osq2: call InnerRequestStop();
    osq3: if (Counts) {
            call Arrive();
          };
    osq4: return;
  }

  \* state-type::complete
  procedure Complete()
    variable d = "none";
  {
    c1: Touch();
        d := disp;
    c2: call OnStopReset();
    c3: \* Call the receiver's completion function.
        Touch();
        if (d = "started") {
          completions := Append(completions, "value");
        } else if (d = "error") {
          \* The visitor does nothing if no error was stored.
          if (errorStored) { completions := Append(completions, "error") };
        } else {
          completions := Append(completions, "stopped");
        };
    c4: \* The receiver may destroy the operation state before its completion
        \* function returns.
        either {
          await alive /\ completions # << >>;
          DestroyOp(self);
        } or {
          skip;
        };
        return;
  }

  \* on_stop.reset()
  procedure OnStopReset() {
    osr1: Touch();
          if (onStop = "registered") { onStop := "reset" };
    osr2: \* Deregistration waits for a callback running on another thread.
          await onStopRunning \in {None, self};
          onStop := "reset";
          return;
  }

  \* start(op) for one child.
  procedure StartChild(sc) {
    st1: child[sc] := "started";
         either {
           \* The child registers a stop callback with stop_src's token.
           Touch();
           if (innerRequested) {
             childCb[sc] := "invoked";
             childCbRunning[sc] := self;
           } else {
             childCb[sc] := "registered";
           };
         } or {
           skip;
         };
    st2: if (childCb[sc] = "invoked" /\ childCbRunning[sc] = self) {
           \* Stop was already requested, so the constructor runs the callback.
           call ChildStopCallback(sc);
         };
    st3: if (childCb[sc] = "invoked" /\ childCbRunning[sc] = self) {
           childCbRunning[sc] := None;
         };
    st4: \* The child may complete before start returns.
         either {
           await child[sc] = "started";
           child[sc] := "claimed";
           with (r \in {"value", "error", "stopped"}) { result[sc] := r };
           call ChildFinish(sc);
         } or {
           skip;
         };
    st5: return;
  }

  \* impls-for<when_all_t>::start
  fair process (main = Main)
    variable cur = None;
  {
    m1: \* on_stop.emplace(get_stop_token(get_env(rcvr)), on-stop-request{...})
        if (outerRequested) {
          onStop := "inline";
          onStopRunning := Main;
          call OnStopRequest();
        } else {
          onStop := "registered";
          goto m3;
        };
    m2: onStopRunning := None;
    m3: while (toStart # {}) {
          Touch();
          with (c \in toStart) {
            toStart := toStart \ {c};
            cur := c;
          };
          call StartChild(cur);
        };
  }

  \* A stop request on the receiver's stop source, or none at all.
  fair process (stopper = Stopper) {
    s1: either {
          outerRequested := TRUE;
          if (onStop = "registered") {
            onStop := "invoked";
            onStopRunning := Stopper;
          } else {
            goto s4;
          };
        } or {
          goto s4;
        };
    s2: call OnStopRequest();
    s3: onStopRunning := None;
    s4: skip;
  }

  \* A child completes on its own thread.
  fair process (worker \in Children) {
    w1: await child[self] = "started";
        child[self] := "claimed";
        with (r \in {"value", "error", "stopped"}) { result[self] := r };
    w2: call ChildFinish(self);
    w3: skip;
  }

  \* Some other thread destroys the operation state after completion.
  fair process (env = Env) {
    e1: await alive /\ completions # << >>;
        DestroyOp(Env);
  }
} *)
\* BEGIN TRANSLATION
CONSTANT defaultInitValue
VARIABLES pc, outerRequested, onStop, onStopRunning, alive, count, disp, 
          errorStored, innerRequested, innerNotifier, innerDestroyed, child, 
          childCb, childCbRunning, toStart, result, completions, uaf, stack, 
          k, cc, fc, kind, old, d, sc, cur

vars == << pc, outerRequested, onStop, onStopRunning, alive, count, disp, 
           errorStored, innerRequested, innerNotifier, innerDestroyed, child, 
           childCb, childCbRunning, toStart, result, completions, uaf, stack, 
           k, cc, fc, kind, old, d, sc, cur >>

ProcSet == {Main} \cup {Stopper} \cup (Children) \cup {Env}

Init == (* Global variables *)
        /\ outerRequested = FALSE
        /\ onStop = "empty"
        /\ onStopRunning = None
        /\ alive = TRUE
        /\ count = Cardinality(Children)
        /\ disp = "started"
        /\ errorStored = FALSE
        /\ innerRequested = FALSE
        /\ innerNotifier = None
        /\ innerDestroyed = FALSE
        /\ child = [c \in Children |-> "idle"]
        /\ childCb = [c \in Children |-> "none"]
        /\ childCbRunning = [c \in Children |-> None]
        /\ toStart = Children
        /\ result = [c \in Children |-> "none"]
        /\ completions = << >>
        /\ uaf = FALSE
        (* Procedure InnerRequestStop *)
        /\ k = [ self \in ProcSet |-> None]
        (* Procedure ChildStopCallback *)
        /\ cc = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure ChildFinish *)
        /\ fc = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure WhenAllComplete *)
        /\ kind = [ self \in ProcSet |-> defaultInitValue]
        /\ old = [ self \in ProcSet |-> "none"]
        (* Procedure Complete *)
        /\ d = [ self \in ProcSet |-> "none"]
        (* Procedure StartChild *)
        /\ sc = [ self \in ProcSet |-> defaultInitValue]
        (* Process main *)
        /\ cur = None
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = Main -> "m1"
                                        [] self = Stopper -> "s1"
                                        [] self \in Children -> "w1"
                                        [] self = Env -> "e1"]

irs1(self) == /\ pc[self] = "irs1"
              /\ IF ~alive
                    THEN /\ uaf' = TRUE
                    ELSE /\ TRUE
                         /\ uaf' = uaf
              /\ IF innerRequested
                    THEN /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                         /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                         /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                         /\ UNCHANGED << innerRequested, innerNotifier >>
                    ELSE /\ innerRequested' = TRUE
                         /\ innerNotifier' = self
                         /\ pc' = [pc EXCEPT ![self] = "irs2"]
                         /\ UNCHANGED << stack, k >>
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerDestroyed, child, 
                              childCb, childCbRunning, toStart, result, 
                              completions, cc, fc, kind, old, d, sc, cur >>

irs2(self) == /\ pc[self] = "irs2"
              /\ IF SyncDestructor /\ innerDestroyed
                    THEN /\ innerNotifier' = None
                         /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                         /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                         /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                         /\ UNCHANGED << childCb, childCbRunning, uaf >>
                    ELSE /\ IF ~alive
                               THEN /\ uaf' = TRUE
                               ELSE /\ TRUE
                                    /\ uaf' = uaf
                         /\ IF \E c \in Children : childCb[c] = "registered"
                               THEN /\ \E c \in {x \in Children : childCb[x] = "registered"}:
                                         /\ childCb' = [childCb EXCEPT ![c] = "invoked"]
                                         /\ childCbRunning' = [childCbRunning EXCEPT ![c] = self]
                                         /\ k' = [k EXCEPT ![self] = c]
                                    /\ pc' = [pc EXCEPT ![self] = "irs3"]
                                    /\ UNCHANGED << innerNotifier, stack >>
                               ELSE /\ innerNotifier' = None
                                    /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                    /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                                    /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                                    /\ UNCHANGED << childCb, childCbRunning >>
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerDestroyed, child, toStart, result, 
                              completions, cc, fc, kind, old, d, sc, cur >>

irs3(self) == /\ pc[self] = "irs3"
              /\ /\ cc' = [cc EXCEPT ![self] = k[self]]
                 /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildStopCallback",
                                                          pc        |->  "irs4",
                                                          cc        |->  cc[self] ] >>
                                                      \o stack[self]]
              /\ pc' = [pc EXCEPT ![self] = "csc1"]
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              childCbRunning, toStart, result, completions, 
                              uaf, k, fc, kind, old, d, sc, cur >>

irs4(self) == /\ pc[self] = "irs4"
              /\ childCbRunning' = [childCbRunning EXCEPT ![k[self]] = None]
              /\ pc' = [pc EXCEPT ![self] = "irs2"]
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              toStart, result, completions, uaf, stack, k, cc, 
                              fc, kind, old, d, sc, cur >>

InnerRequestStop(self) == irs1(self) \/ irs2(self) \/ irs3(self)
                             \/ irs4(self)

csc1(self) == /\ pc[self] = "csc1"
              /\ IF child[cc[self]] = "started"
                    THEN /\ child' = [child EXCEPT ![cc[self]] = "claimed"]
                         /\ result' = [result EXCEPT ![cc[self]] = "stopped"]
                         /\ /\ fc' = [fc EXCEPT ![self] = cc[self]]
                            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                                     pc        |->  "csc2",
                                                                     fc        |->  fc[self] ] >>
                                                                 \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "cf1"]
                    ELSE /\ pc' = [pc EXCEPT ![self] = "csc2"]
                         /\ UNCHANGED << child, result, stack, fc >>
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, childCb, 
                              childCbRunning, toStart, completions, uaf, k, cc, 
                              kind, old, d, sc, cur >>

csc2(self) == /\ pc[self] = "csc2"
              /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
              /\ cc' = [cc EXCEPT ![self] = Head(stack[self]).cc]
              /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              childCbRunning, toStart, result, completions, 
                              uaf, k, fc, kind, old, d, sc, cur >>

ChildStopCallback(self) == csc1(self) \/ csc2(self)

cf1(self) == /\ pc[self] = "cf1"
             /\ IF childCb[fc[self]] # "none"
                   THEN /\ IF ~alive
                              THEN /\ uaf' = TRUE
                              ELSE /\ TRUE
                                   /\ uaf' = uaf
                        /\ IF childCb[fc[self]] = "registered"
                              THEN /\ childCb' = [childCb EXCEPT ![fc[self]] = "removed"]
                              ELSE /\ TRUE
                                   /\ UNCHANGED childCb
                   ELSE /\ TRUE
                        /\ UNCHANGED << childCb, uaf >>
             /\ pc' = [pc EXCEPT ![self] = "cf2"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, 
                             childCbRunning, toStart, result, completions, 
                             stack, k, cc, fc, kind, old, d, sc, cur >>

cf2(self) == /\ pc[self] = "cf2"
             /\ childCbRunning[fc[self]] \in {None, self}
             /\ pc' = [pc EXCEPT ![self] = "cf3"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             stack, k, cc, fc, kind, old, d, sc, cur >>

cf3(self) == /\ pc[self] = "cf3"
             /\ /\ kind' = [kind EXCEPT ![self] = result[fc[self]]]
                /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "WhenAllComplete",
                                                         pc        |->  "cf4",
                                                         old       |->  old[self],
                                                         kind      |->  kind[self] ] >>
                                                     \o stack[self]]
             /\ old' = [old EXCEPT ![self] = "none"]
             /\ pc' = [pc EXCEPT ![self] = "wa1"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, fc, d, sc, cur >>

cf4(self) == /\ pc[self] = "cf4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ fc' = [fc EXCEPT ![self] = Head(stack[self]).fc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, kind, old, d, sc, cur >>

ChildFinish(self) == cf1(self) \/ cf2(self) \/ cf3(self) \/ cf4(self)

wa1(self) == /\ pc[self] = "wa1"
             /\ IF ~alive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ old' = [old EXCEPT ![self] = disp]
             /\ IF kind[self] = "error"
                   THEN /\ disp' = "error"
                   ELSE /\ IF kind[self] = "stopped" /\ disp = "started"
                              THEN /\ disp' = "stopped"
                              ELSE /\ TRUE
                                   /\ disp' = disp
             /\ pc' = [pc EXCEPT ![self] = "wa2"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, errorStored, innerRequested, innerNotifier, 
                             innerDestroyed, child, childCb, childCbRunning, 
                             toStart, result, completions, stack, k, cc, fc, 
                             kind, d, sc, cur >>

wa2(self) == /\ pc[self] = "wa2"
             /\ IF    (kind[self] = "error" /\ old[self] # "error")
                   \/ (kind[self] = "stopped" /\ old[self] = "started")
                   THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "InnerRequestStop",
                                                                 pc        |->  "wa3",
                                                                 k         |->  k[self] ] >>
                                                             \o stack[self]]
                        /\ k' = [k EXCEPT ![self] = None]
                        /\ pc' = [pc EXCEPT ![self] = "irs1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "wa3"]
                        /\ UNCHANGED << stack, k >>
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             cc, fc, kind, old, d, sc, cur >>

wa3(self) == /\ pc[self] = "wa3"
             /\ IF ~alive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF kind[self] = "error" /\ old[self] # "error"
                   THEN /\ errorStored' = TRUE
                   ELSE /\ TRUE
                        /\ UNCHANGED errorStored
             /\ pc' = [pc EXCEPT ![self] = "wa4"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, innerRequested, innerNotifier, 
                             innerDestroyed, child, childCb, childCbRunning, 
                             toStart, result, completions, stack, k, cc, fc, 
                             kind, old, d, sc, cur >>

wa4(self) == /\ pc[self] = "wa4"
             /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Arrive",
                                                      pc        |->  "wa5" ] >>
                                                  \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "ar1"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, fc, kind, old, d, sc, cur >>

wa5(self) == /\ pc[self] = "wa5"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ old' = [old EXCEPT ![self] = Head(stack[self]).old]
             /\ kind' = [kind EXCEPT ![self] = Head(stack[self]).kind]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, fc, d, sc, cur >>

WhenAllComplete(self) == wa1(self) \/ wa2(self) \/ wa3(self) \/ wa4(self)
                            \/ wa5(self)

ar1(self) == /\ pc[self] = "ar1"
             /\ IF ~alive
                   THEN /\ uaf' = TRUE
                   ELSE /\ TRUE
                        /\ uaf' = uaf
             /\ IF count = 1
                   THEN /\ count' = 0
                        /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Complete",
                                                                 pc        |->  "ar2",
                                                                 d         |->  d[self] ] >>
                                                             \o stack[self]]
                        /\ d' = [d EXCEPT ![self] = "none"]
                        /\ pc' = [pc EXCEPT ![self] = "c1"]
                   ELSE /\ count' = count - 1
                        /\ pc' = [pc EXCEPT ![self] = "ar2"]
                        /\ UNCHANGED << stack, d >>
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             disp, errorStored, innerRequested, innerNotifier, 
                             innerDestroyed, child, childCb, childCbRunning, 
                             toStart, result, completions, k, cc, fc, kind, 
                             old, sc, cur >>

ar2(self) == /\ pc[self] = "ar2"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, fc, kind, old, d, sc, cur >>

Arrive(self) == ar1(self) \/ ar2(self)

osq1(self) == /\ pc[self] = "osq1"
              /\ IF Counts
                    THEN /\ IF ~alive
                               THEN /\ uaf' = TRUE
                               ELSE /\ TRUE
                                    /\ uaf' = uaf
                         /\ IF Fix = "guardedCount" /\ count = 0
                               THEN /\ count' = 1
                                    /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                    /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                               ELSE /\ count' = count + 1
                                    /\ pc' = [pc EXCEPT ![self] = "osq2"]
                                    /\ stack' = stack
                    ELSE /\ pc' = [pc EXCEPT ![self] = "osq2"]
                         /\ UNCHANGED << count, uaf, stack >>
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              disp, errorStored, innerRequested, innerNotifier, 
                              innerDestroyed, child, childCb, childCbRunning, 
                              toStart, result, completions, k, cc, fc, kind, 
                              old, d, sc, cur >>

osq2(self) == /\ pc[self] = "osq2"
              /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "InnerRequestStop",
                                                       pc        |->  "osq3",
                                                       k         |->  k[self] ] >>
                                                   \o stack[self]]
              /\ k' = [k EXCEPT ![self] = None]
              /\ pc' = [pc EXCEPT ![self] = "irs1"]
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              childCbRunning, toStart, result, completions, 
                              uaf, cc, fc, kind, old, d, sc, cur >>

osq3(self) == /\ pc[self] = "osq3"
              /\ IF Counts
                    THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Arrive",
                                                                  pc        |->  "osq4" ] >>
                                                              \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "ar1"]
                    ELSE /\ pc' = [pc EXCEPT ![self] = "osq4"]
                         /\ stack' = stack
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              childCbRunning, toStart, result, completions, 
                              uaf, k, cc, fc, kind, old, d, sc, cur >>

osq4(self) == /\ pc[self] = "osq4"
              /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
              /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
              /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                              count, disp, errorStored, innerRequested, 
                              innerNotifier, innerDestroyed, child, childCb, 
                              childCbRunning, toStart, result, completions, 
                              uaf, k, cc, fc, kind, old, d, sc, cur >>

OnStopRequest(self) == osq1(self) \/ osq2(self) \/ osq3(self) \/ osq4(self)

c1(self) == /\ pc[self] = "c1"
            /\ IF ~alive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ d' = [d EXCEPT ![self] = disp]
            /\ pc' = [pc EXCEPT ![self] = "c2"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, toStart, result, completions, 
                            stack, k, cc, fc, kind, old, sc, cur >>

c2(self) == /\ pc[self] = "c2"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "OnStopReset",
                                                     pc        |->  "c3" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "osr1"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, toStart, result, completions, uaf, 
                            k, cc, fc, kind, old, d, sc, cur >>

c3(self) == /\ pc[self] = "c3"
            /\ IF ~alive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ IF d[self] = "started"
                  THEN /\ completions' = Append(completions, "value")
                  ELSE /\ IF d[self] = "error"
                             THEN /\ IF errorStored
                                        THEN /\ completions' = Append(completions, "error")
                                        ELSE /\ TRUE
                                             /\ UNCHANGED completions
                             ELSE /\ completions' = Append(completions, "stopped")
            /\ pc' = [pc EXCEPT ![self] = "c4"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, toStart, result, stack, k, cc, fc, 
                            kind, old, d, sc, cur >>

c4(self) == /\ pc[self] = "c4"
            /\ \/ /\ alive /\ completions # << >>
                  /\ IF SyncDestructor /\ innerNotifier = self
                        THEN /\ innerDestroyed' = TRUE
                             /\ alive' = FALSE
                        ELSE /\ ~SyncDestructor \/ innerNotifier = None
                             /\ alive' = FALSE
                             /\ UNCHANGED innerDestroyed
               \/ /\ TRUE
                  /\ UNCHANGED <<alive, innerDestroyed>>
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ d' = [d EXCEPT ![self] = Head(stack[self]).d]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, count, disp, 
                            errorStored, innerRequested, innerNotifier, child, 
                            childCb, childCbRunning, toStart, result, 
                            completions, uaf, k, cc, fc, kind, old, sc, cur >>

Complete(self) == c1(self) \/ c2(self) \/ c3(self) \/ c4(self)

osr1(self) == /\ pc[self] = "osr1"
              /\ IF ~alive
                    THEN /\ uaf' = TRUE
                    ELSE /\ TRUE
                         /\ uaf' = uaf
              /\ IF onStop = "registered"
                    THEN /\ onStop' = "reset"
                    ELSE /\ TRUE
                         /\ UNCHANGED onStop
              /\ pc' = [pc EXCEPT ![self] = "osr2"]
              /\ UNCHANGED << outerRequested, onStopRunning, alive, count, 
                              disp, errorStored, innerRequested, innerNotifier, 
                              innerDestroyed, child, childCb, childCbRunning, 
                              toStart, result, completions, stack, k, cc, fc, 
                              kind, old, d, sc, cur >>

osr2(self) == /\ pc[self] = "osr2"
              /\ onStopRunning \in {None, self}
              /\ onStop' = "reset"
              /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
              /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
              /\ UNCHANGED << outerRequested, onStopRunning, alive, count, 
                              disp, errorStored, innerRequested, innerNotifier, 
                              innerDestroyed, child, childCb, childCbRunning, 
                              toStart, result, completions, uaf, k, cc, fc, 
                              kind, old, d, sc, cur >>

OnStopReset(self) == osr1(self) \/ osr2(self)

st1(self) == /\ pc[self] = "st1"
             /\ child' = [child EXCEPT ![sc[self]] = "started"]
             /\ \/ /\ IF ~alive
                         THEN /\ uaf' = TRUE
                         ELSE /\ TRUE
                              /\ uaf' = uaf
                   /\ IF innerRequested
                         THEN /\ childCb' = [childCb EXCEPT ![sc[self]] = "invoked"]
                              /\ childCbRunning' = [childCbRunning EXCEPT ![sc[self]] = self]
                         ELSE /\ childCb' = [childCb EXCEPT ![sc[self]] = "registered"]
                              /\ UNCHANGED childCbRunning
                \/ /\ TRUE
                   /\ UNCHANGED <<childCb, childCbRunning, uaf>>
             /\ pc' = [pc EXCEPT ![self] = "st2"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, toStart, result, 
                             completions, stack, k, cc, fc, kind, old, d, sc, 
                             cur >>

st2(self) == /\ pc[self] = "st2"
             /\ IF childCb[sc[self]] = "invoked" /\ childCbRunning[sc[self]] = self
                   THEN /\ /\ cc' = [cc EXCEPT ![self] = sc[self]]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildStopCallback",
                                                                    pc        |->  "st3",
                                                                    cc        |->  cc[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "csc1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "st3"]
                        /\ UNCHANGED << stack, cc >>
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, fc, kind, old, d, sc, cur >>

st3(self) == /\ pc[self] = "st3"
             /\ IF childCb[sc[self]] = "invoked" /\ childCbRunning[sc[self]] = self
                   THEN /\ childCbRunning' = [childCbRunning EXCEPT ![sc[self]] = None]
                   ELSE /\ TRUE
                        /\ UNCHANGED childCbRunning
             /\ pc' = [pc EXCEPT ![self] = "st4"]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             toStart, result, completions, uaf, stack, k, cc, 
                             fc, kind, old, d, sc, cur >>

st4(self) == /\ pc[self] = "st4"
             /\ \/ /\ child[sc[self]] = "started"
                   /\ child' = [child EXCEPT ![sc[self]] = "claimed"]
                   /\ \E r \in {"value", "error", "stopped"}:
                        result' = [result EXCEPT ![sc[self]] = r]
                   /\ /\ fc' = [fc EXCEPT ![self] = sc[self]]
                      /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                               pc        |->  "st5",
                                                               fc        |->  fc[self] ] >>
                                                           \o stack[self]]
                   /\ pc' = [pc EXCEPT ![self] = "cf1"]
                \/ /\ TRUE
                   /\ pc' = [pc EXCEPT ![self] = "st5"]
                   /\ UNCHANGED <<child, result, stack, fc>>
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, childCb, 
                             childCbRunning, toStart, completions, uaf, k, cc, 
                             kind, old, d, sc, cur >>

st5(self) == /\ pc[self] = "st5"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ sc' = [sc EXCEPT ![self] = Head(stack[self]).sc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                             count, disp, errorStored, innerRequested, 
                             innerNotifier, innerDestroyed, child, childCb, 
                             childCbRunning, toStart, result, completions, uaf, 
                             k, cc, fc, kind, old, d, cur >>

StartChild(self) == st1(self) \/ st2(self) \/ st3(self) \/ st4(self)
                       \/ st5(self)

m1 == /\ pc[Main] = "m1"
      /\ IF outerRequested
            THEN /\ onStop' = "inline"
                 /\ onStopRunning' = Main
                 /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "OnStopRequest",
                                                          pc        |->  "m2" ] >>
                                                      \o stack[Main]]
                 /\ pc' = [pc EXCEPT ![Main] = "osq1"]
            ELSE /\ onStop' = "registered"
                 /\ pc' = [pc EXCEPT ![Main] = "m3"]
                 /\ UNCHANGED << onStopRunning, stack >>
      /\ UNCHANGED << outerRequested, alive, count, disp, errorStored, 
                      innerRequested, innerNotifier, innerDestroyed, child, 
                      childCb, childCbRunning, toStart, result, completions, 
                      uaf, k, cc, fc, kind, old, d, sc, cur >>

m2 == /\ pc[Main] = "m2"
      /\ onStopRunning' = None
      /\ pc' = [pc EXCEPT ![Main] = "m3"]
      /\ UNCHANGED << outerRequested, onStop, alive, count, disp, errorStored, 
                      innerRequested, innerNotifier, innerDestroyed, child, 
                      childCb, childCbRunning, toStart, result, completions, 
                      uaf, stack, k, cc, fc, kind, old, d, sc, cur >>

m3 == /\ pc[Main] = "m3"
      /\ IF toStart # {}
            THEN /\ IF ~alive
                       THEN /\ uaf' = TRUE
                       ELSE /\ TRUE
                            /\ uaf' = uaf
                 /\ \E c \in toStart:
                      /\ toStart' = toStart \ {c}
                      /\ cur' = c
                 /\ /\ sc' = [sc EXCEPT ![Main] = cur']
                    /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "StartChild",
                                                             pc        |->  "m3",
                                                             sc        |->  sc[Main] ] >>
                                                         \o stack[Main]]
                 /\ pc' = [pc EXCEPT ![Main] = "st1"]
            ELSE /\ pc' = [pc EXCEPT ![Main] = "Done"]
                 /\ UNCHANGED << toStart, uaf, stack, sc, cur >>
      /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, count, 
                      disp, errorStored, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, result, 
                      completions, k, cc, fc, kind, old, d >>

main == m1 \/ m2 \/ m3

s1 == /\ pc[Stopper] = "s1"
      /\ \/ /\ outerRequested' = TRUE
            /\ IF onStop = "registered"
                  THEN /\ onStop' = "invoked"
                       /\ onStopRunning' = Stopper
                       /\ pc' = [pc EXCEPT ![Stopper] = "s2"]
                  ELSE /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
                       /\ UNCHANGED << onStop, onStopRunning >>
         \/ /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
            /\ UNCHANGED <<outerRequested, onStop, onStopRunning>>
      /\ UNCHANGED << alive, count, disp, errorStored, innerRequested, 
                      innerNotifier, innerDestroyed, child, childCb, 
                      childCbRunning, toStart, result, completions, uaf, stack, 
                      k, cc, fc, kind, old, d, sc, cur >>

s2 == /\ pc[Stopper] = "s2"
      /\ stack' = [stack EXCEPT ![Stopper] = << [ procedure |->  "OnStopRequest",
                                                  pc        |->  "s3" ] >>
                                              \o stack[Stopper]]
      /\ pc' = [pc EXCEPT ![Stopper] = "osq1"]
      /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, count, 
                      disp, errorStored, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, toStart, 
                      result, completions, uaf, k, cc, fc, kind, old, d, sc, 
                      cur >>

s3 == /\ pc[Stopper] = "s3"
      /\ onStopRunning' = None
      /\ pc' = [pc EXCEPT ![Stopper] = "s4"]
      /\ UNCHANGED << outerRequested, onStop, alive, count, disp, errorStored, 
                      innerRequested, innerNotifier, innerDestroyed, child, 
                      childCb, childCbRunning, toStart, result, completions, 
                      uaf, stack, k, cc, fc, kind, old, d, sc, cur >>

s4 == /\ pc[Stopper] = "s4"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Stopper] = "Done"]
      /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, count, 
                      disp, errorStored, innerRequested, innerNotifier, 
                      innerDestroyed, child, childCb, childCbRunning, toStart, 
                      result, completions, uaf, stack, k, cc, fc, kind, old, d, 
                      sc, cur >>

stopper == s1 \/ s2 \/ s3 \/ s4

w1(self) == /\ pc[self] = "w1"
            /\ child[self] = "started"
            /\ child' = [child EXCEPT ![self] = "claimed"]
            /\ \E r \in {"value", "error", "stopped"}:
                 result' = [result EXCEPT ![self] = r]
            /\ pc' = [pc EXCEPT ![self] = "w2"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, childCb, 
                            childCbRunning, toStart, completions, uaf, stack, 
                            k, cc, fc, kind, old, d, sc, cur >>

w2(self) == /\ pc[self] = "w2"
            /\ /\ fc' = [fc EXCEPT ![self] = self]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ChildFinish",
                                                        pc        |->  "w3",
                                                        fc        |->  fc[self] ] >>
                                                    \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "cf1"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, toStart, result, completions, uaf, 
                            k, cc, kind, old, d, sc, cur >>

w3(self) == /\ pc[self] = "w3"
            /\ TRUE
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << outerRequested, onStop, onStopRunning, alive, 
                            count, disp, errorStored, innerRequested, 
                            innerNotifier, innerDestroyed, child, childCb, 
                            childCbRunning, toStart, result, completions, uaf, 
                            stack, k, cc, fc, kind, old, d, sc, cur >>

worker(self) == w1(self) \/ w2(self) \/ w3(self)

e1 == /\ pc[Env] = "e1"
      /\ alive /\ completions # << >>
      /\ IF SyncDestructor /\ innerNotifier = Env
            THEN /\ innerDestroyed' = TRUE
                 /\ alive' = FALSE
            ELSE /\ ~SyncDestructor \/ innerNotifier = None
                 /\ alive' = FALSE
                 /\ UNCHANGED innerDestroyed
      /\ pc' = [pc EXCEPT ![Env] = "Done"]
      /\ UNCHANGED << outerRequested, onStop, onStopRunning, count, disp, 
                      errorStored, innerRequested, innerNotifier, child, 
                      childCb, childCbRunning, toStart, result, completions, 
                      uaf, stack, k, cc, fc, kind, old, d, sc, cur >>

env == e1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == main \/ stopper \/ env
           \/ (\E self \in ProcSet:  \/ InnerRequestStop(self)
                                     \/ ChildStopCallback(self)
                                     \/ ChildFinish(self) \/ WhenAllComplete(self)
                                     \/ Arrive(self) \/ OnStopRequest(self)
                                     \/ Complete(self) \/ OnStopReset(self)
                                     \/ StartChild(self))
           \/ (\E self \in Children: worker(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(main)
           /\ WF_vars(OnStopRequest(Main))
           /\ WF_vars(StartChild(Main))
           /\ WF_vars(InnerRequestStop(Main))
           /\ WF_vars(ChildStopCallback(Main))
           /\ WF_vars(ChildFinish(Main))
           /\ WF_vars(WhenAllComplete(Main))
           /\ WF_vars(Arrive(Main))
           /\ WF_vars(Complete(Main))
           /\ WF_vars(OnStopReset(Main))
        /\ /\ WF_vars(stopper)
           /\ WF_vars(OnStopRequest(Stopper))
           /\ WF_vars(InnerRequestStop(Stopper))
           /\ WF_vars(ChildStopCallback(Stopper))
           /\ WF_vars(ChildFinish(Stopper))
           /\ WF_vars(WhenAllComplete(Stopper))
           /\ WF_vars(Arrive(Stopper))
           /\ WF_vars(Complete(Stopper))
           /\ WF_vars(OnStopReset(Stopper))
        /\ \A self \in Children : /\ WF_vars(worker(self))
                                  /\ WF_vars(ChildFinish(self))
                                  /\ WF_vars(InnerRequestStop(self))
                                  /\ WF_vars(ChildStopCallback(self))
                                  /\ WF_vars(WhenAllComplete(self))
                                  /\ WF_vars(Arrive(self))
                                  /\ WF_vars(Complete(self))
                                  /\ WF_vars(OnStopReset(self))
        /\ WF_vars(env)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* The receiver is completed at most once.
AtMostOnce == Len(completions) <= 1

\* No member of the operation state is used after the state is destroyed.
NoUseAfterDestroy == ~uaf

\* The receiver is completed only after every child has completed, and the
\* completion matches what the children did: a value if all sent values, an
\* error if any sent an error, and stopped otherwise. With "guardedCount",
\* a late on-stop-request can leave count at one.
CompletionMatches ==
  completions # << >> =>
    /\ \A c \in Children : result[c] # "none"
    /\ count = 0 \/ (Fix = "guardedCount" /\ count = 1)
    /\ (completions[1] = "value") <=> (\A c \in Children : result[c] = "value")
    /\ (completions[1] = "error") <=> (\E c \in Children : result[c] = "error")

\* on_stop is deregistered before the receiver is completed.
OnStopGone == completions # << >> => onStop = "reset"

\* The receiver is completed, and every call returns.
Completes ==
  <>[](/\ Len(completions) = 1
       /\ \A p \in ProcSet : stack[p] = << >>)

=============================================================================
