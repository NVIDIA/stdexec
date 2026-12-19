-------------------------- MODULE ConnectAwaitable --------------------------
(***************************************************************************)
(* connect-awaitable ([exec.connect]/3-5): the operation state that        *)
(* connect makes for an awaitable that is not otherwise a sender.          *)
(*                                                                         *)
(* The operation state, operation-state-task, owns a coroutine. start()    *)
(* resumes it. The coroutine awaits the awaitable and then completes the   *)
(* receiver: with a value, with an error if awaiting threw, or, through    *)
(* the promise's unhandled_stopped, with stopped. The destructor of the    *)
(* operation state destroys the coroutine.                                 *)
(*                                                                         *)
(* The receiver may destroy the operation state inside the completion      *)
(* call, or leave that to its owner. The awaitable is any conforming one:  *)
(* it is ready, or it throws, or it suspends the coroutine and then        *)
(* either reports stopped at once or hands the coroutine handle to another *)
(* thread, which resumes the coroutine or reports stopped.                 *)
(*                                                                         *)
(* Two constants turn a requirement off:                                   *)
(*                                                                         *)
(*   - CompleteFrom = "body" calls the completion function from the body   *)
(*     of the coroutine. The draft calls it from await_suspend of the      *)
(*     exposition-only suspend-complete, when the coroutine is suspended.  *)
(*   - AwaitableTouches = TRUE is an awaitable whose await_suspend uses    *)
(*     its awaiter, which is in the coroutine frame, after it has handed   *)
(*     the handle to the other thread.                                     *)
(*                                                                         *)
(* The operation state may also be destroyed without being started: the    *)
(* coroutine is then destroyed at its initial suspend point, and the       *)
(* receiver is not completed.                                              *)
(*                                                                         *)
(* Not modeled: allocation of the coroutine frame; await_suspend returning *)
(* a bool or a handle, which resume the coroutine on the same thread and   *)
(* are the "ready" and "throws" cases here.                                *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS CompleteFrom, AwaitableTouches

ASSUME
  /\ CompleteFrom \in {"suspended", "body"}
  /\ AwaitableTouches \in BOOLEAN

(* --algorithm ConnectAwaitable {
  variables
    coro = "initial",    \* "initial", "running", "suspended", "destroyed"
    started = FALSE,     \* start() was called
    handle = FALSE,      \* the awaitable gave the handle to the worker
    completions = 0,     \* calls to a completion function of the receiver
    destroyReq = FALSE,  \* the receiver left the destruction to its owner
    bad = {};            \* what went wrong

  \* A use of something in the coroutine frame: the promise, the awaitable,
  \* its awaiter, a local of the coroutine.
  macro UseFrame() {
    if (coro = "destroyed") { bad := bad \cup {"frame"} }
  }

  \* ~operation-state-task: coro.destroy().
  procedure Destroy() {
   d1: if (coro = "destroyed") {
         bad := bad \cup {"double"}
       } else if (coro = "running") {
         bad := bad \cup {"destroy-running"}
       };
       coro := "destroyed";
       return;
  }

  \* Complete the receiver. fromBody: reached from the body of the
  \* coroutine, by co_await suspend-complete(...); otherwise from
  \* unhandled_stopped, with the coroutine suspended in the awaitable.
  procedure Complete(fromBody) {
   k1: UseFrame();
       if (fromBody /\ CompleteFrom = "suspended") { coro := "suspended" };
   k2: completions := completions + 1;
       either { call Destroy() } or { destroyReq := TRUE };
   k3: return;  \* nothing in the frame is used after the call
  }

  \* start(): coro.resume(), which runs the coroutine to its first
  \* suspension.
  procedure Start() {
   b0: UseFrame();
       coro := "running";
   b1: either { goto bv }             \* the awaitable is ready
       or { goto be }                 \* awaiting throws
       or { coro := "suspended" };    \* it suspends the coroutine
   b2: UseFrame();                    \* await_suspend, in the awaiter
       either { call Complete(FALSE); goto br }  \* unhandled_stopped
       or { skip };
   b3: UseFrame();
       handle := TRUE;
   b4: if (AwaitableTouches) { UseFrame() };
   br: return;
   bv: call Complete(TRUE);
       goto br;
   be: call Complete(TRUE);
       goto br;
  }

  fair process (starter = "starter") {
   s0: either { started := TRUE; call Start() }
       or { call Destroy() };  \* destroyed without being started
   s1: skip;  \* start() uses nothing after resume() returns
  }

  \* The thread the awaitable completes on.
  fair process (worker = "worker") {
   w0: await handle;
       either {
         \* coroutine_handle::resume
         if (coro = "destroyed") {
           bad := bad \cup {"frame"}
         } else if (coro # "suspended") {
           bad := bad \cup {"resume-running"}
         };
         coro := "running";
   w1:   call Complete(TRUE);
       } or {
         \* promise().unhandled_stopped()
         call Complete(FALSE);
       };
   w2: skip;
  }

  \* Whoever owns the operation state, if the receiver did not destroy it.
  fair process (owner = "owner") {
   o0: await destroyReq;
       call Destroy();
   o1: skip;
  }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "8e22468f" /\ chksum(tla) = "3f3ce81c")
CONSTANT defaultInitValue
VARIABLES pc, coro, started, handle, completions, destroyReq, bad, stack, 
          fromBody

vars == << pc, coro, started, handle, completions, destroyReq, bad, stack, 
           fromBody >>

ProcSet == {"starter"} \cup {"worker"} \cup {"owner"}

Init == (* Global variables *)
        /\ coro = "initial"
        /\ started = FALSE
        /\ handle = FALSE
        /\ completions = 0
        /\ destroyReq = FALSE
        /\ bad = {}
        (* Procedure Complete *)
        /\ fromBody = [ self \in ProcSet |-> defaultInitValue]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = "starter" -> "s0"
                                        [] self = "worker" -> "w0"
                                        [] self = "owner" -> "o0"]

d1(self) == /\ pc[self] = "d1"
            /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"double"})
                  ELSE /\ IF coro = "running"
                             THEN /\ bad' = (bad \cup {"destroy-running"})
                             ELSE /\ TRUE
                                  /\ bad' = bad
            /\ coro' = "destroyed"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << started, handle, completions, destroyReq, fromBody >>

Destroy(self) == d1(self)

k1(self) == /\ pc[self] = "k1"
            /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"frame"})
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ IF fromBody[self] /\ CompleteFrom = "suspended"
                  THEN /\ coro' = "suspended"
                  ELSE /\ TRUE
                       /\ coro' = coro
            /\ pc' = [pc EXCEPT ![self] = "k2"]
            /\ UNCHANGED << started, handle, completions, destroyReq, stack, 
                            fromBody >>

k2(self) == /\ pc[self] = "k2"
            /\ completions' = completions + 1
            /\ \/ /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Destroy",
                                                           pc        |->  "k3" ] >>
                                                       \o stack[self]]
                  /\ pc' = [pc EXCEPT ![self] = "d1"]
                  /\ UNCHANGED destroyReq
               \/ /\ destroyReq' = TRUE
                  /\ pc' = [pc EXCEPT ![self] = "k3"]
                  /\ stack' = stack
            /\ UNCHANGED << coro, started, handle, bad, fromBody >>

k3(self) == /\ pc[self] = "k3"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ fromBody' = [fromBody EXCEPT ![self] = Head(stack[self]).fromBody]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << coro, started, handle, completions, destroyReq, 
                            bad >>

Complete(self) == k1(self) \/ k2(self) \/ k3(self)

b0(self) == /\ pc[self] = "b0"
            /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"frame"})
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ coro' = "running"
            /\ pc' = [pc EXCEPT ![self] = "b1"]
            /\ UNCHANGED << started, handle, completions, destroyReq, stack, 
                            fromBody >>

b1(self) == /\ pc[self] = "b1"
            /\ \/ /\ pc' = [pc EXCEPT ![self] = "bv"]
                  /\ coro' = coro
               \/ /\ pc' = [pc EXCEPT ![self] = "be"]
                  /\ coro' = coro
               \/ /\ coro' = "suspended"
                  /\ pc' = [pc EXCEPT ![self] = "b2"]
            /\ UNCHANGED << started, handle, completions, destroyReq, bad, 
                            stack, fromBody >>

b2(self) == /\ pc[self] = "b2"
            /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"frame"})
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ \/ /\ /\ fromBody' = [fromBody EXCEPT ![self] = FALSE]
                     /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Complete",
                                                              pc        |->  "br",
                                                              fromBody  |->  fromBody[self] ] >>
                                                          \o stack[self]]
                  /\ pc' = [pc EXCEPT ![self] = "k1"]
               \/ /\ TRUE
                  /\ pc' = [pc EXCEPT ![self] = "b3"]
                  /\ UNCHANGED <<stack, fromBody>>
            /\ UNCHANGED << coro, started, handle, completions, destroyReq >>

b3(self) == /\ pc[self] = "b3"
            /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"frame"})
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ handle' = TRUE
            /\ pc' = [pc EXCEPT ![self] = "b4"]
            /\ UNCHANGED << coro, started, completions, destroyReq, stack, 
                            fromBody >>

b4(self) == /\ pc[self] = "b4"
            /\ IF AwaitableTouches
                  THEN /\ IF coro = "destroyed"
                             THEN /\ bad' = (bad \cup {"frame"})
                             ELSE /\ TRUE
                                  /\ bad' = bad
                  ELSE /\ TRUE
                       /\ bad' = bad
            /\ pc' = [pc EXCEPT ![self] = "br"]
            /\ UNCHANGED << coro, started, handle, completions, destroyReq, 
                            stack, fromBody >>

br(self) == /\ pc[self] = "br"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << coro, started, handle, completions, destroyReq, 
                            bad, fromBody >>

bv(self) == /\ pc[self] = "bv"
            /\ /\ fromBody' = [fromBody EXCEPT ![self] = TRUE]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Complete",
                                                        pc        |->  "br",
                                                        fromBody  |->  fromBody[self] ] >>
                                                    \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "k1"]
            /\ UNCHANGED << coro, started, handle, completions, destroyReq, 
                            bad >>

be(self) == /\ pc[self] = "be"
            /\ /\ fromBody' = [fromBody EXCEPT ![self] = TRUE]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Complete",
                                                        pc        |->  "br",
                                                        fromBody  |->  fromBody[self] ] >>
                                                    \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "k1"]
            /\ UNCHANGED << coro, started, handle, completions, destroyReq, 
                            bad >>

Start(self) == b0(self) \/ b1(self) \/ b2(self) \/ b3(self) \/ b4(self)
                  \/ br(self) \/ bv(self) \/ be(self)

s0 == /\ pc["starter"] = "s0"
      /\ \/ /\ started' = TRUE
            /\ stack' = [stack EXCEPT !["starter"] = << [ procedure |->  "Start",
                                                          pc        |->  "s1" ] >>
                                                      \o stack["starter"]]
            /\ pc' = [pc EXCEPT !["starter"] = "b0"]
         \/ /\ stack' = [stack EXCEPT !["starter"] = << [ procedure |->  "Destroy",
                                                          pc        |->  "s1" ] >>
                                                      \o stack["starter"]]
            /\ pc' = [pc EXCEPT !["starter"] = "d1"]
            /\ UNCHANGED started
      /\ UNCHANGED << coro, handle, completions, destroyReq, bad, fromBody >>

s1 == /\ pc["starter"] = "s1"
      /\ TRUE
      /\ pc' = [pc EXCEPT !["starter"] = "Done"]
      /\ UNCHANGED << coro, started, handle, completions, destroyReq, bad, 
                      stack, fromBody >>

starter == s0 \/ s1

w0 == /\ pc["worker"] = "w0"
      /\ handle
      /\ \/ /\ IF coro = "destroyed"
                  THEN /\ bad' = (bad \cup {"frame"})
                  ELSE /\ IF coro # "suspended"
                             THEN /\ bad' = (bad \cup {"resume-running"})
                             ELSE /\ TRUE
                                  /\ bad' = bad
            /\ coro' = "running"
            /\ pc' = [pc EXCEPT !["worker"] = "w1"]
            /\ UNCHANGED <<stack, fromBody>>
         \/ /\ /\ fromBody' = [fromBody EXCEPT !["worker"] = FALSE]
               /\ stack' = [stack EXCEPT !["worker"] = << [ procedure |->  "Complete",
                                                            pc        |->  "w2",
                                                            fromBody  |->  fromBody["worker"] ] >>
                                                        \o stack["worker"]]
            /\ pc' = [pc EXCEPT !["worker"] = "k1"]
            /\ UNCHANGED <<coro, bad>>
      /\ UNCHANGED << started, handle, completions, destroyReq >>

w1 == /\ pc["worker"] = "w1"
      /\ /\ fromBody' = [fromBody EXCEPT !["worker"] = TRUE]
         /\ stack' = [stack EXCEPT !["worker"] = << [ procedure |->  "Complete",
                                                      pc        |->  "w2",
                                                      fromBody  |->  fromBody["worker"] ] >>
                                                  \o stack["worker"]]
      /\ pc' = [pc EXCEPT !["worker"] = "k1"]
      /\ UNCHANGED << coro, started, handle, completions, destroyReq, bad >>

w2 == /\ pc["worker"] = "w2"
      /\ TRUE
      /\ pc' = [pc EXCEPT !["worker"] = "Done"]
      /\ UNCHANGED << coro, started, handle, completions, destroyReq, bad, 
                      stack, fromBody >>

worker == w0 \/ w1 \/ w2

o0 == /\ pc["owner"] = "o0"
      /\ destroyReq
      /\ stack' = [stack EXCEPT !["owner"] = << [ procedure |->  "Destroy",
                                                  pc        |->  "o1" ] >>
                                              \o stack["owner"]]
      /\ pc' = [pc EXCEPT !["owner"] = "d1"]
      /\ UNCHANGED << coro, started, handle, completions, destroyReq, bad, 
                      fromBody >>

o1 == /\ pc["owner"] = "o1"
      /\ TRUE
      /\ pc' = [pc EXCEPT !["owner"] = "Done"]
      /\ UNCHANGED << coro, started, handle, completions, destroyReq, bad, 
                      stack, fromBody >>

owner == o0 \/ o1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == starter \/ worker \/ owner
           \/ (\E self \in ProcSet:  \/ Destroy(self) \/ Complete(self)
                                     \/ Start(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(starter)
           /\ WF_vars(Start("starter"))
           /\ WF_vars(Destroy("starter"))
           /\ WF_vars(Complete("starter"))
        /\ /\ WF_vars(worker)
           /\ WF_vars(Complete("worker"))
           /\ WF_vars(Destroy("worker"))
        /\ WF_vars(owner) /\ WF_vars(Destroy("owner"))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* The receiver is completed at most once.
AtMostOnce == completions <= 1

\* Nothing in the coroutine frame is used after the frame is destroyed.
NoUseAfterDestroy == "frame" \notin bad

\* The coroutine is destroyed only while it is suspended.
DestroyedWhileSuspended == "destroy-running" \notin bad

\* It is resumed only while it is suspended.
ResumedWhileSuspended == "resume-running" \notin bad

\* It is destroyed at most once.
DestroyedOnce == "double" \notin bad

\* An operation state that was not started does not complete its receiver.
NoCompletionUnlessStarted == completions > 0 => started

\* The receiver is completed if the operation was started, the coroutine is
\* destroyed, and every call returns.
Finishes ==
  <>[](/\ completions = (IF started THEN 1 ELSE 0)
       /\ coro = "destroyed"
       /\ \A self \in ProcSet : stack[self] = << >>)

=============================================================================
