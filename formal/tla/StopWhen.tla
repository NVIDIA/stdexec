------------------------------ MODULE StopWhen ------------------------------
(***************************************************************************)
(* The stop token that the exposition-only stop-when adaptor gives its     *)
(* child ([exec.stop.when]).                                               *)
(*                                                                         *)
(* stop-when(sndr, token) connected to a receiver whose stop token,        *)
(* rtoken, can be stopped gives sndr a token of an exposition-only type    *)
(* stoken-t. The draft says of it: stop_requested() is true if it is for   *)
(* either token; and a callback registered with it is invoked when a       *)
(* callback registered with token or with rtoken would be, at most once.   *)
(* It also has to meet the requirements every stop token meets             *)
(* ([stoptoken.concepts]).                                                 *)
(*                                                                         *)
(* A token that is a pair of tokens has no stop state of its own. The      *)
(* model is of the one way to build it that needs none: a fused callback   *)
(* object holds the function, one stop callback for each underlying token, *)
(* and a small atomic state that says whether the function was called.     *)
(* The underlying stop states follow the protocol of StopToken.tla.        *)
(*                                                                         *)
(* A thread can call request_stop on an underlying stop state, construct a *)
(* fused callback, or destroy one. A callback's function can do the same,  *)
(* so each thread has a call stack.                                        *)
(*                                                                         *)
(* Order is the sequence of underlying stop states. With one element the   *)
(* fused token is an ordinary token, which is the control.                 *)
(*                                                                         *)
(* Design chooses how the fused callback decides to call its function:     *)
(*                                                                         *)
(*   "noflag"    each underlying callback calls the function.              *)
(*   "pair"      each underlying callback tests and sets a flag, and the   *)
(*               one that set it calls the function.                       *)
(*   "deferred"  as "pair", but an underlying callback that runs before    *)
(*               the fused constructor has finished only records that it   *)
(*               ran. The constructor then calls the function itself, as   *)
(*               its last act.                                             *)
(*                                                                         *)
(* CrossDestroy says whether a callback's function may destroy a fused     *)
(* callback other than its own.                                            *)
(*                                                                         *)
(* Not modeled: stop_possible and disengaged tokens, more than one call to *)
(* request_stop on a stop state, and the sender and operation state that   *)
(* stop-when produces.                                                     *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS
  Threads,       \* the threads
  Fused,         \* fused callback objects; each is constructed once
  Order,         \* the underlying stop states, in the order of registration
  None,          \* a value that is none of the above
  MaxDepth,      \* bound on the nesting of operations in callbacks
  Design,        \* see above
  CrossDestroy   \* see above

Sources == {Order[i] : i \in 1..Len(Order)}

\* Values for Order: the two tokens of stop-when, and one token alone.
OrderTwo == <<"token", "rtoken">>
OrderOne == <<"token">>

ASSUME
  /\ None \notin Threads \cup Fused \cup Sources
  /\ MaxDepth \in Nat \ {0}
  /\ Design \in {"noflag", "pair", "deferred"}
  /\ CrossDestroy \in BOOLEAN

VARIABLES
  stop,      \* which stop states have received a stop request
  sub,       \* the underlying stop callbacks of each fused callback
  fc,        \* the state of each fused callback object
  stack,     \* each thread's call stack
  requests,  \* history: stop states on which request_stop was called
  returned,  \* history: stop states whose request_stop has returned
  bad        \* history: what went wrong

vars == <<stop, sub, fc, stack, requests, returned, bad>>

(***************************************************************************)
(* A fused callback object.                                                *)
(*                                                                         *)
(*   life       where the object is in its lifetime                        *)
(*   phase      the atomic state: "constructing" and "fired" are used by   *)
(*              the "deferred" design only                                 *)
(*   ctor       the thread executing its constructor, if any               *)
(*   fnOn       the threads its function is executing on                   *)
(*   calls      history: how many times the function was called            *)
(*   destroyer  history: the thread that destroyed the object              *)
(*   early      history: it was constructed before any stop request        *)
(***************************************************************************)
Lives == {"unborn", "constructing", "alive", "destroying", "dead"}
Phases == {"constructing", "fired", "ready", "called"}

(***************************************************************************)
(* An underlying stop callback, as in StopToken.tla.                       *)
(***************************************************************************)
SubInit ==
  [built |-> FALSE, registered |-> FALSE, everRegistered |-> FALSE,
   running |-> None]

Frame(op, f, s, pc) == [op |-> op, f |-> f, s |-> s, pc |-> pc]

Depth(t) == Len(stack[t])
Top(t) == stack[t][Depth(t)]
Pop(t) == [stack EXCEPT ![t] = SubSeq(@, 1, Len(@) - 1)]
SetTop(t, f) == [stack EXCEPT ![t] = [@ EXCEPT ![Len(@)] = f]]
Push(t, f) == [stack EXCEPT ![t] = Append(@, f)]
SetTopPush(t, f, g) ==
  [stack EXCEPT ![t] = Append([@ EXCEPT ![Len(@)] = f], g)]

InFrame(t, op) == Depth(t) > 0 /\ Top(t).op = op

\* A thread can call an operation from its top level or from a function.
CanCall(t) ==
  /\ Depth(t) < MaxDepth
  /\ Depth(t) > 0 => Top(t).op = "body"

AnyStop == \E s \in Sources : stop[s]

Init ==
  /\ stop = [s \in Sources |-> FALSE]
  /\ sub = [f \in Fused |-> [s \in Sources |-> SubInit]]
  /\ fc = [f \in Fused |->
             [ life |-> "unborn", phase |-> "ready", ctor |-> None,
               fnOn |-> {}, calls |-> 0, destroyer |-> None,
               early |-> FALSE ]]
  /\ stack = [t \in Threads |-> << >>]
  /\ requests = {}
  /\ returned = {}
  /\ bad = {}

(***************************************************************************)
(* request_stop on an underlying stop state                                *)
(***************************************************************************)

CallRequestStop(t, s) ==
  /\ CanCall(t)
  /\ s \notin requests
  /\ requests' = requests \cup {s}
  /\ stack' = Push(t, Frame("request", None, s, "rmw"))
  /\ UNCHANGED <<stop, sub, fc, returned, bad>>

RequestRMW(t) ==
  /\ InFrame(t, "request")
  /\ Top(t).pc = "rmw"
  /\ stop' = [stop EXCEPT ![Top(t).s] = TRUE]
  /\ stack' = SetTop(t, [Top(t) EXCEPT !.pc = "notify"])
  /\ UNCHANGED <<sub, fc, requests, returned, bad>>

\* The thread that made the request invokes a registered underlying
\* callback.
NotifyOne(t, f) ==
  /\ InFrame(t, "request")
  /\ Top(t).pc = "notify"
  /\ LET s == Top(t).s IN
       /\ sub[f][s].registered
       /\ sub' = [sub EXCEPT ![f][s].registered = FALSE,
                             ![f][s].running = t]
       /\ stack' = Push(t, Frame("sub", f, s, "test"))
  /\ UNCHANGED <<stop, fc, requests, returned, bad>>

NotifyDone(t) ==
  /\ InFrame(t, "request")
  /\ Top(t).pc = "notify"
  /\ \A f \in Fused : ~sub[f][Top(t).s].registered
  /\ returned' = returned \cup {Top(t).s}
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stop, sub, fc, requests, bad>>

(***************************************************************************)
(* An underlying callback                                                  *)
(***************************************************************************)

CallFn(t, f) ==
  fc' = [fc EXCEPT ![f].phase = "called",
                   ![f].fnOn = @ \cup {t},
                   ![f].calls = @ + 1]

\* Decide, in one atomic step, whether to call the function.
SubTest(t) ==
  /\ InFrame(t, "sub")
  /\ Top(t).pc = "test"
  /\ LET f == Top(t).f
         ret == [Top(t) EXCEPT !.pc = "ret"]
         call == \/ Design = "noflag"
                 \/ fc[f].phase = "ready"
     IN  IF call
           THEN /\ CallFn(t, f)
                /\ stack' = SetTopPush(t, ret, Frame("body", f, None, "run"))
           ELSE /\ fc' = [fc EXCEPT ![f].phase =
                            IF @ = "constructing" THEN "fired" ELSE @]
                /\ stack' = SetTop(t, ret)
  /\ UNCHANGED <<stop, sub, requests, returned, bad>>

SubReturn(t) ==
  /\ InFrame(t, "sub")
  /\ Top(t).pc = "ret"
  /\ sub' = [sub EXCEPT ![Top(t).f][Top(t).s].running = None]
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stop, fc, requests, returned, bad>>

BodyReturn(t) ==
  /\ InFrame(t, "body")
  /\ LET f == Top(t).f IN
       fc' = IF Top(t).pc = "inline"
               THEN [fc EXCEPT ![f].fnOn = @ \ {t},
                               ![f].ctor = None,
                               ![f].life = IF @ = "constructing"
                                             THEN "alive" ELSE @]
               ELSE [fc EXCEPT ![f].fnOn = @ \ {t}]
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stop, sub, requests, returned, bad>>

(***************************************************************************)
(* Constructing a fused callback                                           *)
(***************************************************************************)

Construct(t, f) ==
  /\ CanCall(t)
  /\ fc[f].life = "unborn"
  /\ fc' = [fc EXCEPT ![f].life = "constructing",
                      ![f].ctor = t,
                      ![f].phase = IF Design = "deferred"
                                     THEN "constructing" ELSE "ready"]
  /\ stack' = Push(t, Frame("ctor", f, None, 1))
  /\ UNCHANGED <<stop, sub, requests, returned, bad>>

\* Construct the next underlying callback: a stoppable callback
\* registration with that stop state, which is atomic. Except in the
\* "deferred" design, the constructor uses the object no more once the last
\* one is in its stop state's list.
CtorRegister(t) ==
  /\ InFrame(t, "ctor")
  /\ Top(t).pc <= Len(Order)
  /\ LET f == Top(t).f
         s == Order[Top(t).pc]
         last == /\ Top(t).pc = Len(Order)
                 /\ Design # "deferred"
                 /\ ~stop[s]
         next == [Top(t) EXCEPT !.pc = @ + 1]
         inv == Frame("sub", f, s, "test")
     IN  /\ IF stop[s]
              THEN /\ sub' = [sub EXCEPT ![f][s].built = TRUE,
                                         ![f][s].running = t]
                   /\ stack' = SetTopPush(t, next, inv)
              ELSE /\ sub' = [sub EXCEPT ![f][s].built = TRUE,
                                         ![f][s].registered = TRUE,
                                         ![f][s].everRegistered = TRUE]
                   /\ stack' = IF last THEN Pop(t) ELSE SetTop(t, next)
         /\ fc' = IF last
                    THEN [fc EXCEPT ![f].ctor = None,
                                    ![f].early = ~AnyStop,
                                    ![f].life = IF @ = "constructing"
                                                  THEN "alive" ELSE @]
                    ELSE fc
  /\ UNCHANGED <<stop, requests, returned, bad>>

\* The constructor's last act. In the "deferred" design it publishes the
\* object and, if an underlying callback has run, calls the function. As
\* with any stop callback, the lifetime of an object whose function is
\* called by its constructor begins when the function returns.
CtorFinish(t) ==
  /\ InFrame(t, "ctor")
  /\ Top(t).pc = Len(Order) + 1
  /\ LET f == Top(t).f
         done == [fc[f] EXCEPT !.ctor = None,
                               !.early = ~AnyStop,
                               !.life = IF @ = "constructing"
                                          THEN "alive" ELSE @]
     IN  CASE fc[f].phase = "constructing" ->
                /\ fc' = [fc EXCEPT ![f] = [done EXCEPT !.phase = "ready"]]
                /\ stack' = Pop(t)
           [] fc[f].phase = "fired" ->
                /\ CallFn(t, f)
                /\ stack' = SetTop(t, Frame("body", f, None, "inline"))
           [] OTHER ->
                /\ fc' = [fc EXCEPT ![f] = done]
                /\ stack' = Pop(t)
  /\ UNCHANGED <<stop, sub, requests, returned, bad>>

(***************************************************************************)
(* Destroying a fused callback                                             *)
(***************************************************************************)

\* A function may destroy its own callback object. It cannot tell whether
\* the constructor has returned on the thread that is constructing it.
OwnBody(t, f) == InFrame(t, "body") /\ Top(t).f = f

Destroy(t, f) ==
  /\ CanCall(t)
  /\ \/ fc[f].life = "alive"
     \/ fc[f].life = "constructing" /\ OwnBody(t, f) /\ fc[f].ctor # t
  /\ Depth(t) > 0 => (OwnBody(t, f) \/ CrossDestroy)
  /\ fc' = [fc EXCEPT ![f].life = "destroying", ![f].destroyer = t]
  /\ bad' = IF fc[f].ctor # None THEN bad \cup {"ctor"} ELSE bad
  /\ stack' = Push(t, Frame("destroy", f, None, Len(Order)))
  /\ UNCHANGED <<stop, sub, requests, returned>>

\* Destroy the underlying callbacks in reverse order. Each is removed from
\* its stop state's list, and then the destructor waits if that callback is
\* running on another thread.
DestroyRemove(t) ==
  /\ InFrame(t, "destroy")
  /\ Top(t).pc \in 1..Len(Order)
  /\ LET f == Top(t).f
         s == Order[Top(t).pc]
     IN  /\ sub[f][s].registered \/ sub[f][s].running \in {None, t}
         /\ sub' = [sub EXCEPT ![f][s].registered = FALSE]
         /\ IF sub[f][s].running \in {None, t}
              THEN stack' = SetTop(t, [Top(t) EXCEPT !.pc = @ - 1])
              ELSE UNCHANGED stack
  /\ UNCHANGED <<stop, fc, requests, returned, bad>>

DestroyFinish(t) ==
  /\ InFrame(t, "destroy")
  /\ Top(t).pc = 0
  /\ fc' = [fc EXCEPT ![Top(t).f].life = "dead"]
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stop, sub, requests, returned, bad>>

Step(t) ==
  \/ \E s \in Sources : CallRequestStop(t, s)
  \/ RequestRMW(t)
  \/ \E f \in Fused : NotifyOne(t, f)
  \/ NotifyDone(t)
  \/ SubTest(t)
  \/ SubReturn(t)
  \/ BodyReturn(t)
  \/ \E f \in Fused : Construct(t, f)
  \/ CtorRegister(t)
  \/ CtorFinish(t)
  \/ \E f \in Fused : Destroy(t, f)
  \/ DestroyRemove(t)
  \/ DestroyFinish(t)

Next == \E t \in Threads : Step(t)

Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Step(t))

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* The function of a fused callback is called at most once.
AtMostOnce == \A f \in Fused : fc[f].calls <= 1

\* It is called only if a stop request was made on an underlying state.
InvokedOnlyAfterStop == \A f \in Fused : fc[f].calls > 0 => AnyStop

\* No callback is lost: if stop was requested on an underlying state, a
\* fused callback within its lifetime either still has its callback for
\* that state pending, or its function was called.
NoLostCallback ==
  \A f \in Fused : \A s \in Sources :
    (stop[s] /\ fc[f].life = "alive")
      => \/ fc[f].calls >= 1
         \/ sub[f][s].registered
         \/ sub[f][s].running # None

\* A fused callback is not destroyed while its constructor is executing.
NotDestroyedInConstructor == "ctor" \notin bad

\* Once the destructor has returned, nothing of the callback is registered
\* or running, except on the thread that destroyed it.
QuietAfterDestroy ==
  \A f \in Fused :
    fc[f].life = "dead" =>
      /\ fc[f].fnOn \subseteq {fc[f].destroyer}
      /\ \A s \in Sources :
           /\ ~sub[f][s].registered
           /\ sub[f][s].running \in {None, fc[f].destroyer}

\* The functions of two callbacks that were both registered before any
\* stop request do not execute at the same time on different threads. One
\* stop state guarantees this: the thread that makes the request executes
\* them.
Serial ==
  \A f, g \in Fused :
    (f # g /\ fc[f].early /\ fc[g].early)
      => \A t \in fc[f].fnOn : fc[g].fnOn \subseteq {t}

\* A function is never called after the destructor has returned.
NoCallAfterDestroy ==
  [][\A f \in Fused :
       fc[f].life = "dead" => fc'[f].calls = fc[f].calls]_vars

\* Every operation returns; no destructor waits forever.
Termination == <>[](\A t \in Threads : stack[t] = << >>)

=============================================================================
