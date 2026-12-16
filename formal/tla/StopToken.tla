----------------------------- MODULE StopToken -----------------------------
(***************************************************************************)
(* The stop-state protocol of [thread.stoptoken]: stop requests, callback  *)
(* registration and callback deregistration ([stoptoken.concepts]).        *)
(*                                                                         *)
(* One stop state is shared by a set of threads. A thread can:             *)
(*                                                                         *)
(*   - call request_stop;                                                  *)
(*   - construct a stop callback object, which registers a callback or,    *)
(*     if stop was already requested, invokes it at once on that thread;   *)
(*   - destroy a stop callback object, which deregisters the callback and  *)
(*     waits if the callback is running on another thread.                 *)
(*                                                                         *)
(* A callback's body can do the same three things, so each thread has a    *)
(* call stack. This covers a callback that destroys its own callback       *)
(* object, one that destroys another, and one that registers a new one.    *)
(*                                                                         *)
(* What is modeled is the protocol the concepts require, not an            *)
(* implementation of it. Each step below is one of the protocol's atomic   *)
(* decisions. An implementation with locks or atomics would be a separate  *)
(* module that refines this one.                                           *)
(*                                                                         *)
(* Two constants turn a requirement off, to show that the properties       *)
(* depend on it:                                                           *)
(*                                                                         *)
(*   - AtomicRegistration = FALSE splits registration into "see that stop  *)
(*     was not requested" and "add to the list". A stop request can fall   *)
(*     between the two, and the callback is never invoked.                 *)
(*   - BlockingDeregistration = FALSE lets the destructor return while the *)
(*     callback is running on another thread.                              *)
(*                                                                         *)
(* Not modeled: disengaged tokens, stop_possible and ownership of the stop *)
(* state, callbacks that block on something other than the stop state, and *)
(* the "synchronizes with" requirements. Steps interleave, so every        *)
(* thread sees every earlier step.                                         *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS
  Threads,                \* the threads that use the stop state
  Callbacks,              \* stop callback objects; each is constructed once
  None,                   \* a value that is neither a thread nor a callback
  MaxRequests,            \* how many calls to request_stop are made in all
  MaxDepth,               \* bound on the nesting of operations in callbacks
  AtomicRegistration,     \* see above
  BlockingDeregistration  \* see above

ASSUME
  /\ None \notin Threads
  /\ None \notin Callbacks
  /\ MaxRequests \in Nat
  /\ MaxDepth \in Nat \ {0}
  /\ AtomicRegistration \in BOOLEAN
  /\ BlockingDeregistration \in BOOLEAN

VARIABLES
  stopRequested,  \* the stop state has received a stop request
  cb,             \* the state of each stop callback object
  stack,          \* each thread's call stack
  requests,       \* history: calls to request_stop started
  returned,       \* history: calls to request_stop that have returned
  winners         \* history: calls to request_stop that returned true

vars == <<stopRequested, cb, stack, requests, returned, winners>>

(***************************************************************************)
(* A stop callback object.                                                 *)
(*                                                                         *)
(*   life            where the object is in its lifetime                   *)
(*   registered      its callback is in the stop state's list              *)
(*   everRegistered  its constructor added the callback to the list        *)
(*   running         the thread its callback is executing on, if any       *)
(*   calls           history: how many times the callback was invoked      *)
(*   destroyer       history: the thread that destroyed the object         *)
(***************************************************************************)
Lives == {"unborn", "constructing", "alive", "destroying", "dead"}

CallbackState ==
  [ life : Lives,
    registered : BOOLEAN,
    everRegistered : BOOLEAN,
    running : Threads \cup {None},
    calls : Nat,
    destroyer : Threads \cup {None} ]

(***************************************************************************)
(* A stack frame. "body" is a callback's body, from which further          *)
(* operations can be called.                                               *)
(***************************************************************************)
Frame(op, c, pc) == [op |-> op, c |-> c, pc |-> pc]

Frames ==
  [op : {"request"}, c : {None}, pc : {"rmw", "notify"}] \cup
  [op : {"body"}, c : Callbacks, pc : {"run"}] \cup
  [op : {"construct"}, c : Callbacks, pc : {"add"}] \cup
  [op : {"destroy"}, c : Callbacks, pc : {"wait"}]

Depth(t) == Len(stack[t])
Top(t) == stack[t][Depth(t)]
Push(t, f) == [stack EXCEPT ![t] = Append(@, f)]
Pop(t) == [stack EXCEPT ![t] = SubSeq(@, 1, Len(@) - 1)]
SetTop(t, f) == [stack EXCEPT ![t] = [@ EXCEPT ![Len(@)] = f]]

InFrame(t, op, pc) ==
  /\ Depth(t) > 0
  /\ Top(t).op = op
  /\ Top(t).pc = pc

\* A thread can call an operation from its top level or from a callback body.
CanCall(t) ==
  /\ Depth(t) < MaxDepth
  /\ IF Depth(t) = 0 THEN TRUE ELSE Top(t).op = "body"

Init ==
  /\ stopRequested = FALSE
  /\ cb = [c \in Callbacks |->
             [ life |-> "unborn",
               registered |-> FALSE,
               everRegistered |-> FALSE,
               running |-> None,
               calls |-> 0,
               destroyer |-> None ]]
  /\ stack = [t \in Threads |-> << >>]
  /\ requests = 0
  /\ returned = 0
  /\ winners = 0

(***************************************************************************)
(* request_stop                                                            *)
(***************************************************************************)

CallRequestStop(t) ==
  /\ CanCall(t)
  /\ requests < MaxRequests
  /\ requests' = requests + 1
  /\ stack' = Push(t, Frame("request", None, "rmw"))
  /\ UNCHANGED <<stopRequested, cb, returned, winners>>

\* Decide whether a stop request was already made and, if not, make one.
\* This is a single atomic step, as the stop request operation requires.
RequestRMW(t) ==
  /\ InFrame(t, "request", "rmw")
  /\ IF stopRequested
       THEN /\ stack' = Pop(t)
            /\ returned' = returned + 1
            /\ UNCHANGED stopRequested
       ELSE /\ stopRequested' = TRUE
            /\ stack' = SetTop(t, Frame("request", None, "notify"))
            /\ UNCHANGED returned
  /\ UNCHANGED <<cb, requests, winners>>

\* The thread that made the request invokes a registered callback. The order
\* is unconstrained.
NotifyOne(t, c) ==
  /\ InFrame(t, "request", "notify")
  /\ cb[c].registered
  /\ cb' = [cb EXCEPT ![c].registered = FALSE,
                      ![c].running = t,
                      ![c].calls = @ + 1]
  /\ stack' = Push(t, Frame("body", c, "run"))
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

\* No registered callbacks are left: request_stop returns true.
NotifyDone(t) ==
  /\ InFrame(t, "request", "notify")
  /\ \A c \in Callbacks : ~cb[c].registered
  /\ stack' = Pop(t)
  /\ returned' = returned + 1
  /\ winners' = winners + 1
  /\ UNCHANGED <<stopRequested, cb, requests>>

(***************************************************************************)
(* Constructing a stop callback object: callback registration              *)
(***************************************************************************)

\* Stop was already requested: invoke the callback now, on this thread, and
\* do not add it to the list.
InvokeInline(t, c) ==
  /\ cb' = [cb EXCEPT ![c].life = "constructing",
                      ![c].running = t,
                      ![c].calls = @ + 1]
  /\ stack' = Push(t, Frame("body", c, "run"))

AddToList(c) ==
  cb' = [cb EXCEPT ![c].life = "alive",
                   ![c].registered = TRUE,
                   ![c].everRegistered = TRUE]

Construct(t, c) ==
  /\ CanCall(t)
  /\ cb[c].life = "unborn"
  /\ IF stopRequested
       THEN InvokeInline(t, c)
       ELSE IF AtomicRegistration
              THEN /\ AddToList(c)
                   /\ UNCHANGED stack
              ELSE /\ cb' = [cb EXCEPT ![c].life = "constructing"]
                   /\ stack' = Push(t, Frame("construct", c, "add"))
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

\* Only when AtomicRegistration is FALSE: the second half of a registration
\* that saw no stop request.
ConstructAdd(t) ==
  /\ InFrame(t, "construct", "add")
  /\ AddToList(Top(t).c)
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

\* A callback returns. If it was invoked by its constructor, the object's
\* lifetime begins.
BodyReturn(t) ==
  /\ InFrame(t, "body", "run")
  /\ LET c == Top(t).c IN
       cb' = [cb EXCEPT ![c].running = None,
                        ![c].life = IF @ = "constructing" THEN "alive" ELSE @]
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

(***************************************************************************)
(* Destroying a stop callback object: callback deregistration              *)
(***************************************************************************)

\* Remove the callback from the list. Then wait, but only if the callback was
\* registered and is running on another thread.
Destroy(t, c) ==
  /\ CanCall(t)
  /\ cb[c].life = "alive"
  /\ LET wait == /\ BlockingDeregistration
                 /\ cb[c].everRegistered
                 /\ cb[c].running \notin {None, t}
     IN  /\ cb' = [cb EXCEPT ![c].registered = FALSE,
                             ![c].destroyer = t,
                             ![c].life = IF wait THEN "destroying" ELSE "dead"]
         /\ stack' = IF wait THEN Push(t, Frame("destroy", c, "wait"))
                             ELSE stack
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

\* The callback has returned on the other thread: the destructor returns.
DestroyWait(t) ==
  /\ InFrame(t, "destroy", "wait")
  /\ LET c == Top(t).c IN
       /\ cb[c].running = None
       /\ cb' = [cb EXCEPT ![c].life = "dead"]
  /\ stack' = Pop(t)
  /\ UNCHANGED <<stopRequested, requests, returned, winners>>

Step(t) ==
  \/ CallRequestStop(t)
  \/ RequestRMW(t)
  \/ \E c \in Callbacks : NotifyOne(t, c)
  \/ NotifyDone(t)
  \/ \E c \in Callbacks : Construct(t, c)
  \/ ConstructAdd(t)
  \/ BodyReturn(t)
  \/ \E c \in Callbacks : Destroy(t, c)
  \/ DestroyWait(t)

Next == \E t \in Threads : Step(t)

\* Every thread that can take a step eventually does.
Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Step(t))

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

TypeOK ==
  /\ stopRequested \in BOOLEAN
  /\ cb \in [Callbacks -> CallbackState]
  /\ stack \in [Threads -> Seq(Frames)]
  /\ requests \in 0..MaxRequests
  /\ returned \in 0..MaxRequests
  /\ winners \in 0..MaxRequests

\* A callback is invoked at most once.
AtMostOnce == \A c \in Callbacks : cb[c].calls <= 1

\* A callback is invoked only if a stop request was made.
InvokedOnlyAfterStop == \A c \in Callbacks : cb[c].calls > 0 => stopRequested

\* At most one call to request_stop returns true.
OneWinner == winners <= 1

\* After any call to request_stop returns, stop has been requested.
ReturnedMeansRequested == returned > 0 => stopRequested

\* Only an object within its lifetime has a callback in the list.
RegisteredIsAlive ==
  \A c \in Callbacks : cb[c].registered => cb[c].life = "alive"

\* A callback object that was constructed after the stop request had its
\* callback invoked by the constructor.
ConstructedAfterStopWasInvoked ==
  \A c \in Callbacks :
    (cb[c].life \in {"alive", "destroying", "dead"} /\ ~cb[c].everRegistered)
      => cb[c].calls = 1

\* No callback is lost: once the call to request_stop that made the request
\* has returned, every registered callback was invoked or was deregistered
\* first.
NoLostCallback ==
  winners = 1 =>
    \A c \in Callbacks :
      cb[c].everRegistered =>
        cb[c].calls = 1 \/ cb[c].life \in {"destroying", "dead"}

\* Once the destructor has returned, the callback is not in the list and is
\* not running, except on the thread that destroyed it. That exception is a
\* callback that destroys its own callback object.
QuietAfterDestroy ==
  \A c \in Callbacks :
    cb[c].life = "dead" =>
      /\ ~cb[c].registered
      /\ cb[c].running \in {None, cb[c].destroyer}

\* A stop request is never withdrawn.
StopIsPermanent == [][stopRequested => stopRequested']_vars

\* A callback is never invoked after its destructor has returned.
NoCallAfterDestroy ==
  [][\A c \in Callbacks :
       cb[c].life = "dead" => cb'[c].calls = cb[c].calls]_vars

\* Every operation returns. In particular no destructor waits forever, and
\* the call to request_stop that made the request returns.
Termination == <>[](\A t \in Threads : stack[t] = << >>)

=============================================================================
