--------------------------- MODULE CountingScope ---------------------------
(***************************************************************************)
(* simple_counting_scope and counting_scope ([exec.counting.scopes]).      *)
(*                                                                         *)
(* A scope counts associations. Each association is held by an operation   *)
(* (a "work") for as long as the operation exists. A join operation        *)
(* completes when the count is zero, and after that the scope can be       *)
(* destroyed.                                                              *)
(*                                                                         *)
(* The draft says close, try-associate, disassociate and                   *)
(* start-join-sender behave as atomic operations in a single total order.  *)
(* So each is one step here. The exception is disassociate: when it moves  *)
(* the scope to joined it then calls complete() on every registered join   *)
(* operation, and a note says that any of those calls can destroy the      *)
(* scope. Those calls are separate steps.                                  *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   Main      owns the scope. It associates some works, may close the     *)
(*             scope, may request stop, and then starts a join operation.  *)
(*             The continuation of that join may destroy the scope.        *)
(*   Works     each work, once associated, may associate another work,     *)
(*             may close the scope, and (counting_scope only) may either   *)
(*             register a stop callback or request stop. Then it           *)
(*             completes: its operation state is destroyed and its         *)
(*             association released.                                       *)
(*   Joiners   start further join operations while the scope is alive.     *)
(*   Sched     completes join operations whose completion was scheduled.   *)
(*             (complete() starts a schedule operation on the join         *)
(*             receiver's start scheduler, which may complete inline or    *)
(*             later.)                                                     *)
(*                                                                         *)
(* A work with a stop callback completes inside the callback, on the       *)
(* thread that requested stop, unless it has already completed.            *)
(*                                                                         *)
(* The model only makes calls that a correct program can make: every       *)
(* caller either holds an association or calls before Main's join has      *)
(* completed. OutsideStop adds the one exception, described below. In      *)
(* that configuration a use of the scope that merely races with its        *)
(* destruction on another thread is the program's error, and NoRacingUse   *)
(* leaves those behaviors out.                                             *)
(*                                                                         *)
(* Constants:                                                              *)
(*                                                                         *)
(*   MaxAssoc        max_associations.                                     *)
(*   Spawns          how many works Main tries to associate.               *)
(*   WithStop        TRUE for counting_scope, FALSE for                    *)
(*                   simple_counting_scope.                                *)
(*   OutsideStop     after starting its join, Main calls request_stop      *)
(*                   while the scope is alive, holding no association.     *)
(*   SyncDestructor  the stop source's destructor cooperates with a        *)
(*                   request_stop that is still executing, as stdexec's    *)
(*                   inplace_stop_source does. The draft says nothing      *)
(*                   about that destructor.                                *)
(*   TouchAfterJoined                                                      *)
(*                   disassociate uses the scope again after it has moved  *)
(*                   it to joined, before each call to complete(): for     *)
(*                   example to take the list of registered join           *)
(*                   operations. A mutation. It shows that the move to     *)
(*                   joined and the taking of that list have to be one     *)
(*                   step, because a join started in between completes     *)
(*                   at once and its continuation can destroy the scope.   *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
  Works, ExtraJoiners, Main, Sched, None,
  MaxAssoc, Spawns,
  WithStop, OutsideStop, SyncDestructor, TouchAfterJoined

Joiners == {Main} \cup ExtraJoiners

ASSUME
  /\ MaxAssoc \in Nat \ {0}
  /\ Spawns \in Nat
  /\ {WithStop, OutsideStop, SyncDestructor, TouchAfterJoined} \subseteq BOOLEAN
  /\ Cardinality(Works \cup Joiners \cup {Sched, None})
       = Cardinality(Works) + Cardinality(ExtraJoiners) + 3

States ==
  {"unused", "open", "closed", "open-and-joining", "closed-and-joining",
   "unused-and-closed", "joined"}

Joining == {"open-and-joining", "closed-and-joining"}

\* The states in which try-associate increments the count.
Accepting == {"unused", "open", "open-and-joining"}

\* The states in which the destructor does not call terminate.
Destructible == {"joined", "unused", "unused-and-closed"}

(*--algorithm CountingScope {
  variables
    \* The scope.
    alive = TRUE,
    state = "unused",
    count = 0,
    registered = {},         \* the registered join operations

    \* counting_scope's s_source.
    ssRequested = FALSE,
    ssNotifier = None,       \* the thread whose request_stop made the request
    ssDestroyed = FALSE,     \* destroyed by a callback on the notifying thread

    \* The works: "none", "running", "claimed" (completing), "destroyed"
    \* (operation state destroyed, association still held), "done".
    wst = [w \in Works |-> "none"],
    wcb = [w \in Works |-> "none"],     \* "none", "registered", "invoked",
                                        \* "removed"
    wcbRunning = [w \in Works |-> None],

    \* The join operations: "idle", "inline", "registered", "scheduled",
    \* "picked", "completed".
    jst = [j \in Joiners |-> "idle"],
    jdone = [j \in Joiners |-> 0],      \* completions of each join receiver

    \* History.
    closeReturned = FALSE,
    assocAfterClose = FALSE,   \* an association was made after close
    assocAfterJoin = FALSE,    \* ... or after a join receiver was completed
    earlyJoin = FALSE,         \* a join receiver was completed while an
                               \* association was held
    badExpects = FALSE,        \* disassociate was called with a zero count
    terminated = FALSE,        \* the destructor called terminate
    destroyedBy = None,
    uaf = FALSE,               \* the scope was used after it was destroyed
    uafBy = None;

  macro Touch(me) {
    if (~alive) { uaf := TRUE; uafBy := me };
  }

  \* try-associate, for the work w.
  macro TryAssociate(me, w) {
    Touch(me);
    if (count < MaxAssoc /\ state \in Accepting) {
      count := count + 1;
      state := IF state = "unused" THEN "open" ELSE state;
      wst[w] := "running";
      assocAfterClose := assocAfterClose \/ closeReturned;
      assocAfterJoin :=
        assocAfterJoin \/ (\E j \in Joiners : jst[j] = "completed");
    };
  }

  \* close()
  macro Close(me) {
    Touch(me);
    state := CASE state = "unused" -> "unused-and-closed"
               [] state = "open" -> "closed"
               [] state = "open-and-joining" -> "closed-and-joining"
               [] OTHER -> state;
    closeReturned := TRUE;
  }

  \* start-join-sender, for the join operation of the thread me.
  macro StartJoin(me) {
    Touch(me);
    if (count = 0) {
      state := "joined";
      jst[me] := "inline";           \* returns true: complete-inline()
    } else {
      state := IF state \in {"open", "open-and-joining"}
                 THEN "open-and-joining" ELSE "closed-and-joining";
      registered := registered \cup {me};
      jst[me] := "registered";
    };
  }

  \* ~Scope()
  macro Destroy(me) {
    \* A cooperating stop-source destructor waits for a request_stop that
    \* is executing on another thread.
    await ~SyncDestructor \/ ssNotifier \in {None, me};
    if (SyncDestructor /\ ssNotifier = me) { ssDestroyed := TRUE };
    terminated := terminated \/ state \notin Destructible;
    destroyedBy := me;
    alive := FALSE;
  }

  \* counting_scope::request_stop(): s_source.request_stop()
  procedure ScopeRequestStop()
    variable k = None;
  {
    rs1: Touch(self);
         if (ssRequested) {
           return;
         } else {
           ssRequested := TRUE;
           ssNotifier := self;
         };
    rs2: if (SyncDestructor /\ ssDestroyed) {
           \* A callback destroyed the stop source. Do not touch it again.
           ssNotifier := None;
           return;
         } else {
           Touch(self);
           if (\E w \in Works : wcb[w] = "registered") {
             with (w \in {x \in Works : wcb[x] = "registered"}) {
               wcb[w] := "invoked";
               wcbRunning[w] := self;
               k := w;
             };
           } else {
             ssNotifier := None;
             return;
           };
         };
    rs3: call WorkStopCallback(k);
    rs4: wcbRunning[k] := None;
         goto rs2;
  }

  \* A work's stop callback: complete now, unless it has already completed.
  procedure WorkStopCallback(cw) {
    sc1: if (wst[cw] = "running") {
           wst[cw] := "claimed";
           call WorkFinish(cw);
         };
    sc2: return;
  }

  \* A work completes: deregister its stop callback, destroy its operation
  \* state, then release its association.
  procedure WorkFinish(fw) {
    wf1: if (wcb[fw] # "none") {
           Touch(self);
           if (wcb[fw] = "registered") { wcb[fw] := "removed" };
         };
    wf2: \* Deregistration waits for a callback running on another thread.
         await wcbRunning[fw] \in {None, self};
    wf3: wst[fw] := "destroyed";
         call Disassociate(fw);
    wf4: return;
  }

  \* disassociate, releasing the association of the work dw.
  procedure Disassociate(dw)
    variables todo = {}, dj = None;
  {
    d1: Touch(self);
        badExpects := badExpects \/ count = 0;
        wst[dw] := "done";
        if (count = 1 /\ state \in Joining) {
          state := "joined";
          todo := registered;
          registered := {};
        } else {
          todo := {};
        };
        count := count - 1;
    d2: while (todo # {}) {
          if (TouchAfterJoined) { Touch(self) };
          with (j \in todo) {
            dj := j;
            todo := todo \ {j};
          };
          call JoinComplete(dj);
        };
    d3: return;
  }

  \* state::complete(): start(op), where op schedules onto the join
  \* receiver's start scheduler. It completes the receiver now or later.
  procedure JoinComplete(cj) {
    jc1: either {
           jst[cj] := "scheduled";
           return;
         } or {
           skip;
         };
    jc2: call CompleteReceiver(cj);
    jc3: return;
  }

  \* The join receiver is completed. Main's continuation may destroy the
  \* scope.
  procedure CompleteReceiver(rj) {
    cr1: jdone[rj] := jdone[rj] + 1;
         jst[rj] := "completed";
         earlyJoin :=
           \/ earlyJoin
           \/ count # 0
           \/ \E w \in Works : wst[w] \in {"running", "claimed", "destroyed"};
    cr2: either {
           await rj = Main /\ alive;
           Destroy(self);
         } or {
           skip;
         };
         return;
  }

  fair process (main = Main)
    variable tries = 0;
  {
    m1: while (tries < Spawns) {
          either {
            await \E n \in Works : wst[n] = "none";
            with (n \in {x \in Works : wst[x] = "none"}) {
              TryAssociate(Main, n);
            };
          } or {
            skip;
          };
          tries := tries + 1;
        };
    m2: either { Close(Main) } or { skip };
    m3: if (WithStop) {
          either { call ScopeRequestStop() } or { skip };
        };
    m4: StartJoin(Main);
    m5: if (jst[Main] = "inline") {
          call CompleteReceiver(Main);
        };
    m6: if (OutsideStop /\ alive) {
          call ScopeRequestStop();
        };
    m7: skip;
  }

  fair process (work \in Works) {
    wk1: await wst[self] # "none";
    wk2: \* Associate another work, through this work's association.
         either {
           await \E n \in Works : wst[n] = "none";
           with (n \in {x \in Works : wst[x] = "none"}) {
             TryAssociate(self, n);
           };
         } or {
           skip;
         };
    wk3: either { Close(self) } or { skip };
    wk4: if (WithStop) {
           either {
             \* A stop callback, registered with the scope's stop token. If
             \* stop was already requested the work just completes.
             Touch(self);
             if (~ssRequested) { wcb[self] := "registered" };
           } or {
             call ScopeRequestStop();
           } or {
             skip;
           };
         };
    wk5: if (wst[self] = "running") {
           wst[self] := "claimed";
           call WorkFinish(self);
         };
    wk6: skip;
  }

  fair process (joiner \in ExtraJoiners) {
    ej1: if (alive) { StartJoin(self) };
    ej2: if (jst[self] = "inline") {
           call CompleteReceiver(self);
         };
    ej3: skip;
  }

  fair process (sched = Sched)
    variable cur = None;
  {
    sd1: await \E j \in Joiners : jst[j] = "scheduled";
         with (j \in {x \in Joiners : jst[x] = "scheduled"}) {
           cur := j;
           jst[j] := "picked";
         };
    sd2: call CompleteReceiver(cur);
    sd3: goto sd1;
  }
} *)
\* BEGIN TRANSLATION
CONSTANT defaultInitValue
VARIABLES pc, alive, state, count, registered, ssRequested, ssNotifier, 
          ssDestroyed, wst, wcb, wcbRunning, jst, jdone, closeReturned, 
          assocAfterClose, assocAfterJoin, earlyJoin, badExpects, terminated, 
          destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, todo, dj, cj, rj, 
          tries, cur

vars == << pc, alive, state, count, registered, ssRequested, ssNotifier, 
           ssDestroyed, wst, wcb, wcbRunning, jst, jdone, closeReturned, 
           assocAfterClose, assocAfterJoin, earlyJoin, badExpects, terminated, 
           destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, todo, dj, cj, rj, 
           tries, cur >>

ProcSet == {Main} \cup (Works) \cup (ExtraJoiners) \cup {Sched}

Init == (* Global variables *)
        /\ alive = TRUE
        /\ state = "unused"
        /\ count = 0
        /\ registered = {}
        /\ ssRequested = FALSE
        /\ ssNotifier = None
        /\ ssDestroyed = FALSE
        /\ wst = [w \in Works |-> "none"]
        /\ wcb = [w \in Works |-> "none"]
        /\ wcbRunning = [w \in Works |-> None]
        /\ jst = [j \in Joiners |-> "idle"]
        /\ jdone = [j \in Joiners |-> 0]
        /\ closeReturned = FALSE
        /\ assocAfterClose = FALSE
        /\ assocAfterJoin = FALSE
        /\ earlyJoin = FALSE
        /\ badExpects = FALSE
        /\ terminated = FALSE
        /\ destroyedBy = None
        /\ uaf = FALSE
        /\ uafBy = None
        (* Procedure ScopeRequestStop *)
        /\ k = [ self \in ProcSet |-> None]
        (* Procedure WorkStopCallback *)
        /\ cw = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure WorkFinish *)
        /\ fw = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure Disassociate *)
        /\ dw = [ self \in ProcSet |-> defaultInitValue]
        /\ todo = [ self \in ProcSet |-> {}]
        /\ dj = [ self \in ProcSet |-> None]
        (* Procedure JoinComplete *)
        /\ cj = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure CompleteReceiver *)
        /\ rj = [ self \in ProcSet |-> defaultInitValue]
        (* Process main *)
        /\ tries = 0
        (* Process sched *)
        /\ cur = None
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = Main -> "m1"
                                        [] self \in Works -> "wk1"
                                        [] self \in ExtraJoiners -> "ej1"
                                        [] self = Sched -> "sd1"]

rs1(self) == /\ pc[self] = "rs1"
             /\ IF ~alive
                   THEN /\ uaf' = TRUE
                        /\ uafBy' = self
                   ELSE /\ TRUE
                        /\ UNCHANGED << uaf, uafBy >>
             /\ IF ssRequested
                   THEN /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                        /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                        /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                        /\ UNCHANGED << ssRequested, ssNotifier >>
                   ELSE /\ ssRequested' = TRUE
                        /\ ssNotifier' = self
                        /\ pc' = [pc EXCEPT ![self] = "rs2"]
                        /\ UNCHANGED << stack, k >>
             /\ UNCHANGED << alive, state, count, registered, ssDestroyed, wst, 
                             wcb, wcbRunning, jst, jdone, closeReturned, 
                             assocAfterClose, assocAfterJoin, earlyJoin, 
                             badExpects, terminated, destroyedBy, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

rs2(self) == /\ pc[self] = "rs2"
             /\ IF SyncDestructor /\ ssDestroyed
                   THEN /\ ssNotifier' = None
                        /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                        /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                        /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                        /\ UNCHANGED << wcb, wcbRunning, uaf, uafBy >>
                   ELSE /\ IF ~alive
                              THEN /\ uaf' = TRUE
                                   /\ uafBy' = self
                              ELSE /\ TRUE
                                   /\ UNCHANGED << uaf, uafBy >>
                        /\ IF \E w \in Works : wcb[w] = "registered"
                              THEN /\ \E w \in {x \in Works : wcb[x] = "registered"}:
                                        /\ wcb' = [wcb EXCEPT ![w] = "invoked"]
                                        /\ wcbRunning' = [wcbRunning EXCEPT ![w] = self]
                                        /\ k' = [k EXCEPT ![self] = w]
                                   /\ pc' = [pc EXCEPT ![self] = "rs3"]
                                   /\ UNCHANGED << ssNotifier, stack >>
                              ELSE /\ ssNotifier' = None
                                   /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                   /\ k' = [k EXCEPT ![self] = Head(stack[self]).k]
                                   /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                                   /\ UNCHANGED << wcb, wcbRunning >>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssDestroyed, wst, jst, jdone, closeReturned, 
                             assocAfterClose, assocAfterJoin, earlyJoin, 
                             badExpects, terminated, destroyedBy, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

rs3(self) == /\ pc[self] = "rs3"
             /\ /\ cw' = [cw EXCEPT ![self] = k[self]]
                /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "WorkStopCallback",
                                                         pc        |->  "rs4",
                                                         cw        |->  cw[self] ] >>
                                                     \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "sc1"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, fw, dw, todo, dj, cj, 
                             rj, tries, cur >>

rs4(self) == /\ pc[self] = "rs4"
             /\ wcbRunning' = [wcbRunning EXCEPT ![k[self]] = None]
             /\ pc' = [pc EXCEPT ![self] = "rs2"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, jst, jdone, 
                             closeReturned, assocAfterClose, assocAfterJoin, 
                             earlyJoin, badExpects, terminated, destroyedBy, 
                             uaf, uafBy, stack, k, cw, fw, dw, todo, dj, cj, 
                             rj, tries, cur >>

ScopeRequestStop(self) == rs1(self) \/ rs2(self) \/ rs3(self) \/ rs4(self)

sc1(self) == /\ pc[self] = "sc1"
             /\ IF wst[cw[self]] = "running"
                   THEN /\ wst' = [wst EXCEPT ![cw[self]] = "claimed"]
                        /\ /\ fw' = [fw EXCEPT ![self] = cw[self]]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "WorkFinish",
                                                                    pc        |->  "sc2",
                                                                    fw        |->  fw[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "wf1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "sc2"]
                        /\ UNCHANGED << wst, stack, fw >>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wcb, wcbRunning, jst, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, dw, todo, dj, cj, 
                             rj, tries, cur >>

sc2(self) == /\ pc[self] = "sc2"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ cw' = [cw EXCEPT ![self] = Head(stack[self]).cw]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, fw, dw, todo, dj, cj, 
                             rj, tries, cur >>

WorkStopCallback(self) == sc1(self) \/ sc2(self)

wf1(self) == /\ pc[self] = "wf1"
             /\ IF wcb[fw[self]] # "none"
                   THEN /\ IF ~alive
                              THEN /\ uaf' = TRUE
                                   /\ uafBy' = self
                              ELSE /\ TRUE
                                   /\ UNCHANGED << uaf, uafBy >>
                        /\ IF wcb[fw[self]] = "registered"
                              THEN /\ wcb' = [wcb EXCEPT ![fw[self]] = "removed"]
                              ELSE /\ TRUE
                                   /\ wcb' = wcb
                   ELSE /\ TRUE
                        /\ UNCHANGED << wcb, uaf, uafBy >>
             /\ pc' = [pc EXCEPT ![self] = "wf2"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcbRunning, jst, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, stack, k, cw, fw, dw, todo, dj, cj, 
                             rj, tries, cur >>

wf2(self) == /\ pc[self] = "wf2"
             /\ wcbRunning[fw[self]] \in {None, self}
             /\ pc' = [pc EXCEPT ![self] = "wf3"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

wf3(self) == /\ pc[self] = "wf3"
             /\ wst' = [wst EXCEPT ![fw[self]] = "destroyed"]
             /\ /\ dw' = [dw EXCEPT ![self] = fw[self]]
                /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Disassociate",
                                                         pc        |->  "wf4",
                                                         todo      |->  todo[self],
                                                         dj        |->  dj[self],
                                                         dw        |->  dw[self] ] >>
                                                     \o stack[self]]
             /\ todo' = [todo EXCEPT ![self] = {}]
             /\ dj' = [dj EXCEPT ![self] = None]
             /\ pc' = [pc EXCEPT ![self] = "d1"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wcb, wcbRunning, jst, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, fw, cj, rj, tries, 
                             cur >>

wf4(self) == /\ pc[self] = "wf4"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ fw' = [fw EXCEPT ![self] = Head(stack[self]).fw]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, dw, todo, dj, cj, 
                             rj, tries, cur >>

WorkFinish(self) == wf1(self) \/ wf2(self) \/ wf3(self) \/ wf4(self)

d1(self) == /\ pc[self] = "d1"
            /\ IF ~alive
                  THEN /\ uaf' = TRUE
                       /\ uafBy' = self
                  ELSE /\ TRUE
                       /\ UNCHANGED << uaf, uafBy >>
            /\ badExpects' = (badExpects \/ count = 0)
            /\ wst' = [wst EXCEPT ![dw[self]] = "done"]
            /\ IF count = 1 /\ state \in Joining
                  THEN /\ state' = "joined"
                       /\ todo' = [todo EXCEPT ![self] = registered]
                       /\ registered' = {}
                  ELSE /\ todo' = [todo EXCEPT ![self] = {}]
                       /\ UNCHANGED << state, registered >>
            /\ count' = count - 1
            /\ pc' = [pc EXCEPT ![self] = "d2"]
            /\ UNCHANGED << alive, ssRequested, ssNotifier, ssDestroyed, wcb, 
                            wcbRunning, jst, jdone, closeReturned, 
                            assocAfterClose, assocAfterJoin, earlyJoin, 
                            terminated, destroyedBy, stack, k, cw, fw, dw, dj, 
                            cj, rj, tries, cur >>

d2(self) == /\ pc[self] = "d2"
            /\ IF todo[self] # {}
                  THEN /\ IF TouchAfterJoined
                             THEN /\ IF ~alive
                                        THEN /\ uaf' = TRUE
                                             /\ uafBy' = self
                                        ELSE /\ TRUE
                                             /\ UNCHANGED << uaf, uafBy >>
                             ELSE /\ TRUE
                                  /\ UNCHANGED << uaf, uafBy >>
                       /\ \E j \in todo[self]:
                            /\ dj' = [dj EXCEPT ![self] = j]
                            /\ todo' = [todo EXCEPT ![self] = todo[self] \ {j}]
                       /\ /\ cj' = [cj EXCEPT ![self] = dj'[self]]
                          /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "JoinComplete",
                                                                   pc        |->  "d2",
                                                                   cj        |->  cj[self] ] >>
                                                               \o stack[self]]
                       /\ pc' = [pc EXCEPT ![self] = "jc1"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "d3"]
                       /\ UNCHANGED << uaf, uafBy, stack, todo, dj, cj >>
            /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                            ssNotifier, ssDestroyed, wst, wcb, wcbRunning, jst, 
                            jdone, closeReturned, assocAfterClose, 
                            assocAfterJoin, earlyJoin, badExpects, terminated, 
                            destroyedBy, k, cw, fw, dw, rj, tries, cur >>

d3(self) == /\ pc[self] = "d3"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ todo' = [todo EXCEPT ![self] = Head(stack[self]).todo]
            /\ dj' = [dj EXCEPT ![self] = Head(stack[self]).dj]
            /\ dw' = [dw EXCEPT ![self] = Head(stack[self]).dw]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                            ssNotifier, ssDestroyed, wst, wcb, wcbRunning, jst, 
                            jdone, closeReturned, assocAfterClose, 
                            assocAfterJoin, earlyJoin, badExpects, terminated, 
                            destroyedBy, uaf, uafBy, k, cw, fw, cj, rj, tries, 
                            cur >>

Disassociate(self) == d1(self) \/ d2(self) \/ d3(self)

jc1(self) == /\ pc[self] = "jc1"
             /\ \/ /\ jst' = [jst EXCEPT ![cj[self]] = "scheduled"]
                   /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                   /\ cj' = [cj EXCEPT ![self] = Head(stack[self]).cj]
                   /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                \/ /\ TRUE
                   /\ pc' = [pc EXCEPT ![self] = "jc2"]
                   /\ UNCHANGED <<jst, stack, cj>>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, fw, dw, todo, dj, 
                             rj, tries, cur >>

jc2(self) == /\ pc[self] = "jc2"
             /\ /\ rj' = [rj EXCEPT ![self] = cj[self]]
                /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "CompleteReceiver",
                                                         pc        |->  "jc3",
                                                         rj        |->  rj[self] ] >>
                                                     \o stack[self]]
             /\ pc' = [pc EXCEPT ![self] = "cr1"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, fw, dw, todo, dj, 
                             cj, tries, cur >>

jc3(self) == /\ pc[self] = "jc3"
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ cj' = [cj EXCEPT ![self] = Head(stack[self]).cj]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, fw, dw, todo, dj, 
                             rj, tries, cur >>

JoinComplete(self) == jc1(self) \/ jc2(self) \/ jc3(self)

cr1(self) == /\ pc[self] = "cr1"
             /\ jdone' = [jdone EXCEPT ![rj[self]] = jdone[rj[self]] + 1]
             /\ jst' = [jst EXCEPT ![rj[self]] = "completed"]
             /\ earlyJoin' = (\/ earlyJoin
                              \/ count # 0
                              \/ \E w \in Works : wst[w] \in {"running", "claimed", "destroyed"})
             /\ pc' = [pc EXCEPT ![self] = "cr2"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             closeReturned, assocAfterClose, assocAfterJoin, 
                             badExpects, terminated, destroyedBy, uaf, uafBy, 
                             stack, k, cw, fw, dw, todo, dj, cj, rj, tries, 
                             cur >>

cr2(self) == /\ pc[self] = "cr2"
             /\ \/ /\ rj[self] = Main /\ alive
                   /\ ~SyncDestructor \/ ssNotifier \in {None, self}
                   /\ IF SyncDestructor /\ ssNotifier = self
                         THEN /\ ssDestroyed' = TRUE
                         ELSE /\ TRUE
                              /\ UNCHANGED ssDestroyed
                   /\ terminated' = (terminated \/ state \notin Destructible)
                   /\ destroyedBy' = self
                   /\ alive' = FALSE
                \/ /\ TRUE
                   /\ UNCHANGED <<alive, ssDestroyed, terminated, destroyedBy>>
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ rj' = [rj EXCEPT ![self] = Head(stack[self]).rj]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << state, count, registered, ssRequested, ssNotifier, 
                             wst, wcb, wcbRunning, jst, jdone, closeReturned, 
                             assocAfterClose, assocAfterJoin, earlyJoin, 
                             badExpects, uaf, uafBy, k, cw, fw, dw, todo, dj, 
                             cj, tries, cur >>

CompleteReceiver(self) == cr1(self) \/ cr2(self)

m1 == /\ pc[Main] = "m1"
      /\ IF tries < Spawns
            THEN /\ \/ /\ \E n \in Works : wst[n] = "none"
                       /\ \E n \in {x \in Works : wst[x] = "none"}:
                            /\ IF ~alive
                                  THEN /\ uaf' = TRUE
                                       /\ uafBy' = Main
                                  ELSE /\ TRUE
                                       /\ UNCHANGED << uaf, uafBy >>
                            /\ IF count < MaxAssoc /\ state \in Accepting
                                  THEN /\ count' = count + 1
                                       /\ state' = (IF state = "unused" THEN "open" ELSE state)
                                       /\ wst' = [wst EXCEPT ![n] = "running"]
                                       /\ assocAfterClose' = (assocAfterClose \/ closeReturned)
                                       /\ assocAfterJoin' = (assocAfterJoin \/ (\E j \in Joiners : jst[j] = "completed"))
                                  ELSE /\ TRUE
                                       /\ UNCHANGED << state, count, wst, 
                                                       assocAfterClose, 
                                                       assocAfterJoin >>
                    \/ /\ TRUE
                       /\ UNCHANGED <<state, count, wst, assocAfterClose, assocAfterJoin, uaf, uafBy>>
                 /\ tries' = tries + 1
                 /\ pc' = [pc EXCEPT ![Main] = "m1"]
            ELSE /\ pc' = [pc EXCEPT ![Main] = "m2"]
                 /\ UNCHANGED << state, count, wst, assocAfterClose, 
                                 assocAfterJoin, uaf, uafBy, tries >>
      /\ UNCHANGED << alive, registered, ssRequested, ssNotifier, ssDestroyed, 
                      wcb, wcbRunning, jst, jdone, closeReturned, earlyJoin, 
                      badExpects, terminated, destroyedBy, stack, k, cw, fw, 
                      dw, todo, dj, cj, rj, cur >>

m2 == /\ pc[Main] = "m2"
      /\ \/ /\ IF ~alive
                  THEN /\ uaf' = TRUE
                       /\ uafBy' = Main
                  ELSE /\ TRUE
                       /\ UNCHANGED << uaf, uafBy >>
            /\ state' = (CASE state = "unused" -> "unused-and-closed"
                           [] state = "open" -> "closed"
                           [] state = "open-and-joining" -> "closed-and-joining"
                           [] OTHER -> state)
            /\ closeReturned' = TRUE
         \/ /\ TRUE
            /\ UNCHANGED <<state, closeReturned, uaf, uafBy>>
      /\ pc' = [pc EXCEPT ![Main] = "m3"]
      /\ UNCHANGED << alive, count, registered, ssRequested, ssNotifier, 
                      ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                      assocAfterClose, assocAfterJoin, earlyJoin, badExpects, 
                      terminated, destroyedBy, stack, k, cw, fw, dw, todo, dj, 
                      cj, rj, tries, cur >>

m3 == /\ pc[Main] = "m3"
      /\ IF WithStop
            THEN /\ \/ /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "ScopeRequestStop",
                                                                pc        |->  "m4",
                                                                k         |->  k[Main] ] >>
                                                            \o stack[Main]]
                       /\ k' = [k EXCEPT ![Main] = None]
                       /\ pc' = [pc EXCEPT ![Main] = "rs1"]
                    \/ /\ TRUE
                       /\ pc' = [pc EXCEPT ![Main] = "m4"]
                       /\ UNCHANGED <<stack, k>>
            ELSE /\ pc' = [pc EXCEPT ![Main] = "m4"]
                 /\ UNCHANGED << stack, k >>
      /\ UNCHANGED << alive, state, count, registered, ssRequested, ssNotifier, 
                      ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                      closeReturned, assocAfterClose, assocAfterJoin, 
                      earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                      uafBy, cw, fw, dw, todo, dj, cj, rj, tries, cur >>

m4 == /\ pc[Main] = "m4"
      /\ IF ~alive
            THEN /\ uaf' = TRUE
                 /\ uafBy' = Main
            ELSE /\ TRUE
                 /\ UNCHANGED << uaf, uafBy >>
      /\ IF count = 0
            THEN /\ state' = "joined"
                 /\ jst' = [jst EXCEPT ![Main] = "inline"]
                 /\ UNCHANGED registered
            ELSE /\ state' = (IF state \in {"open", "open-and-joining"}
                                THEN "open-and-joining" ELSE "closed-and-joining")
                 /\ registered' = (registered \cup {Main})
                 /\ jst' = [jst EXCEPT ![Main] = "registered"]
      /\ pc' = [pc EXCEPT ![Main] = "m5"]
      /\ UNCHANGED << alive, count, ssRequested, ssNotifier, ssDestroyed, wst, 
                      wcb, wcbRunning, jdone, closeReturned, assocAfterClose, 
                      assocAfterJoin, earlyJoin, badExpects, terminated, 
                      destroyedBy, stack, k, cw, fw, dw, todo, dj, cj, rj, 
                      tries, cur >>

m5 == /\ pc[Main] = "m5"
      /\ IF jst[Main] = "inline"
            THEN /\ /\ rj' = [rj EXCEPT ![Main] = Main]
                    /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "CompleteReceiver",
                                                             pc        |->  "m6",
                                                             rj        |->  rj[Main] ] >>
                                                         \o stack[Main]]
                 /\ pc' = [pc EXCEPT ![Main] = "cr1"]
            ELSE /\ pc' = [pc EXCEPT ![Main] = "m6"]
                 /\ UNCHANGED << stack, rj >>
      /\ UNCHANGED << alive, state, count, registered, ssRequested, ssNotifier, 
                      ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                      closeReturned, assocAfterClose, assocAfterJoin, 
                      earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                      uafBy, k, cw, fw, dw, todo, dj, cj, tries, cur >>

m6 == /\ pc[Main] = "m6"
      /\ IF OutsideStop /\ alive
            THEN /\ stack' = [stack EXCEPT ![Main] = << [ procedure |->  "ScopeRequestStop",
                                                          pc        |->  "m7",
                                                          k         |->  k[Main] ] >>
                                                      \o stack[Main]]
                 /\ k' = [k EXCEPT ![Main] = None]
                 /\ pc' = [pc EXCEPT ![Main] = "rs1"]
            ELSE /\ pc' = [pc EXCEPT ![Main] = "m7"]
                 /\ UNCHANGED << stack, k >>
      /\ UNCHANGED << alive, state, count, registered, ssRequested, ssNotifier, 
                      ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                      closeReturned, assocAfterClose, assocAfterJoin, 
                      earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                      uafBy, cw, fw, dw, todo, dj, cj, rj, tries, cur >>

m7 == /\ pc[Main] = "m7"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Main] = "Done"]
      /\ UNCHANGED << alive, state, count, registered, ssRequested, ssNotifier, 
                      ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                      closeReturned, assocAfterClose, assocAfterJoin, 
                      earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                      uafBy, stack, k, cw, fw, dw, todo, dj, cj, rj, tries, 
                      cur >>

main == m1 \/ m2 \/ m3 \/ m4 \/ m5 \/ m6 \/ m7

wk1(self) == /\ pc[self] = "wk1"
             /\ wst[self] # "none"
             /\ pc' = [pc EXCEPT ![self] = "wk2"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

wk2(self) == /\ pc[self] = "wk2"
             /\ \/ /\ \E n \in Works : wst[n] = "none"
                   /\ \E n \in {x \in Works : wst[x] = "none"}:
                        /\ IF ~alive
                              THEN /\ uaf' = TRUE
                                   /\ uafBy' = self
                              ELSE /\ TRUE
                                   /\ UNCHANGED << uaf, uafBy >>
                        /\ IF count < MaxAssoc /\ state \in Accepting
                              THEN /\ count' = count + 1
                                   /\ state' = (IF state = "unused" THEN "open" ELSE state)
                                   /\ wst' = [wst EXCEPT ![n] = "running"]
                                   /\ assocAfterClose' = (assocAfterClose \/ closeReturned)
                                   /\ assocAfterJoin' = (assocAfterJoin \/ (\E j \in Joiners : jst[j] = "completed"))
                              ELSE /\ TRUE
                                   /\ UNCHANGED << state, count, wst, 
                                                   assocAfterClose, 
                                                   assocAfterJoin >>
                \/ /\ TRUE
                   /\ UNCHANGED <<state, count, wst, assocAfterClose, assocAfterJoin, uaf, uafBy>>
             /\ pc' = [pc EXCEPT ![self] = "wk3"]
             /\ UNCHANGED << alive, registered, ssRequested, ssNotifier, 
                             ssDestroyed, wcb, wcbRunning, jst, jdone, 
                             closeReturned, earlyJoin, badExpects, terminated, 
                             destroyedBy, stack, k, cw, fw, dw, todo, dj, cj, 
                             rj, tries, cur >>

wk3(self) == /\ pc[self] = "wk3"
             /\ \/ /\ IF ~alive
                         THEN /\ uaf' = TRUE
                              /\ uafBy' = self
                         ELSE /\ TRUE
                              /\ UNCHANGED << uaf, uafBy >>
                   /\ state' = (CASE state = "unused" -> "unused-and-closed"
                                  [] state = "open" -> "closed"
                                  [] state = "open-and-joining" -> "closed-and-joining"
                                  [] OTHER -> state)
                   /\ closeReturned' = TRUE
                \/ /\ TRUE
                   /\ UNCHANGED <<state, closeReturned, uaf, uafBy>>
             /\ pc' = [pc EXCEPT ![self] = "wk4"]
             /\ UNCHANGED << alive, count, registered, ssRequested, ssNotifier, 
                             ssDestroyed, wst, wcb, wcbRunning, jst, jdone, 
                             assocAfterClose, assocAfterJoin, earlyJoin, 
                             badExpects, terminated, destroyedBy, stack, k, cw, 
                             fw, dw, todo, dj, cj, rj, tries, cur >>

wk4(self) == /\ pc[self] = "wk4"
             /\ IF WithStop
                   THEN /\ \/ /\ IF ~alive
                                    THEN /\ uaf' = TRUE
                                         /\ uafBy' = self
                                    ELSE /\ TRUE
                                         /\ UNCHANGED << uaf, uafBy >>
                              /\ IF ~ssRequested
                                    THEN /\ wcb' = [wcb EXCEPT ![self] = "registered"]
                                    ELSE /\ TRUE
                                         /\ wcb' = wcb
                              /\ pc' = [pc EXCEPT ![self] = "wk5"]
                              /\ UNCHANGED <<stack, k>>
                           \/ /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "ScopeRequestStop",
                                                                       pc        |->  "wk5",
                                                                       k         |->  k[self] ] >>
                                                                   \o stack[self]]
                              /\ k' = [k EXCEPT ![self] = None]
                              /\ pc' = [pc EXCEPT ![self] = "rs1"]
                              /\ UNCHANGED <<wcb, uaf, uafBy>>
                           \/ /\ TRUE
                              /\ pc' = [pc EXCEPT ![self] = "wk5"]
                              /\ UNCHANGED <<wcb, uaf, uafBy, stack, k>>
                   ELSE /\ pc' = [pc EXCEPT ![self] = "wk5"]
                        /\ UNCHANGED << wcb, uaf, uafBy, stack, k >>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcbRunning, jst, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, cw, fw, dw, todo, dj, cj, rj, tries, 
                             cur >>

wk5(self) == /\ pc[self] = "wk5"
             /\ IF wst[self] = "running"
                   THEN /\ wst' = [wst EXCEPT ![self] = "claimed"]
                        /\ /\ fw' = [fw EXCEPT ![self] = self]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "WorkFinish",
                                                                    pc        |->  "wk6",
                                                                    fw        |->  fw[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "wf1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "wk6"]
                        /\ UNCHANGED << wst, stack, fw >>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wcb, wcbRunning, jst, 
                             jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, dw, todo, dj, cj, 
                             rj, tries, cur >>

wk6(self) == /\ pc[self] = "wk6"
             /\ TRUE
             /\ pc' = [pc EXCEPT ![self] = "Done"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

work(self) == wk1(self) \/ wk2(self) \/ wk3(self) \/ wk4(self) \/ wk5(self)
                 \/ wk6(self)

ej1(self) == /\ pc[self] = "ej1"
             /\ IF alive
                   THEN /\ IF ~alive
                              THEN /\ uaf' = TRUE
                                   /\ uafBy' = self
                              ELSE /\ TRUE
                                   /\ UNCHANGED << uaf, uafBy >>
                        /\ IF count = 0
                              THEN /\ state' = "joined"
                                   /\ jst' = [jst EXCEPT ![self] = "inline"]
                                   /\ UNCHANGED registered
                              ELSE /\ state' = (IF state \in {"open", "open-and-joining"}
                                                  THEN "open-and-joining" ELSE "closed-and-joining")
                                   /\ registered' = (registered \cup {self})
                                   /\ jst' = [jst EXCEPT ![self] = "registered"]
                   ELSE /\ TRUE
                        /\ UNCHANGED << state, registered, jst, uaf, uafBy >>
             /\ pc' = [pc EXCEPT ![self] = "ej2"]
             /\ UNCHANGED << alive, count, ssRequested, ssNotifier, 
                             ssDestroyed, wst, wcb, wcbRunning, jdone, 
                             closeReturned, assocAfterClose, assocAfterJoin, 
                             earlyJoin, badExpects, terminated, destroyedBy, 
                             stack, k, cw, fw, dw, todo, dj, cj, rj, tries, 
                             cur >>

ej2(self) == /\ pc[self] = "ej2"
             /\ IF jst[self] = "inline"
                   THEN /\ /\ rj' = [rj EXCEPT ![self] = self]
                           /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "CompleteReceiver",
                                                                    pc        |->  "ej3",
                                                                    rj        |->  rj[self] ] >>
                                                                \o stack[self]]
                        /\ pc' = [pc EXCEPT ![self] = "cr1"]
                   ELSE /\ pc' = [pc EXCEPT ![self] = "ej3"]
                        /\ UNCHANGED << stack, rj >>
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, k, cw, fw, dw, todo, dj, 
                             cj, tries, cur >>

ej3(self) == /\ pc[self] = "ej3"
             /\ TRUE
             /\ pc' = [pc EXCEPT ![self] = "Done"]
             /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                             ssNotifier, ssDestroyed, wst, wcb, wcbRunning, 
                             jst, jdone, closeReturned, assocAfterClose, 
                             assocAfterJoin, earlyJoin, badExpects, terminated, 
                             destroyedBy, uaf, uafBy, stack, k, cw, fw, dw, 
                             todo, dj, cj, rj, tries, cur >>

joiner(self) == ej1(self) \/ ej2(self) \/ ej3(self)

sd1 == /\ pc[Sched] = "sd1"
       /\ \E j \in Joiners : jst[j] = "scheduled"
       /\ \E j \in {x \in Joiners : jst[x] = "scheduled"}:
            /\ cur' = j
            /\ jst' = [jst EXCEPT ![j] = "picked"]
       /\ pc' = [pc EXCEPT ![Sched] = "sd2"]
       /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                       ssNotifier, ssDestroyed, wst, wcb, wcbRunning, jdone, 
                       closeReturned, assocAfterClose, assocAfterJoin, 
                       earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                       uafBy, stack, k, cw, fw, dw, todo, dj, cj, rj, tries >>

sd2 == /\ pc[Sched] = "sd2"
       /\ /\ rj' = [rj EXCEPT ![Sched] = cur]
          /\ stack' = [stack EXCEPT ![Sched] = << [ procedure |->  "CompleteReceiver",
                                                    pc        |->  "sd3",
                                                    rj        |->  rj[Sched] ] >>
                                                \o stack[Sched]]
       /\ pc' = [pc EXCEPT ![Sched] = "cr1"]
       /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                       ssNotifier, ssDestroyed, wst, wcb, wcbRunning, jst, 
                       jdone, closeReturned, assocAfterClose, assocAfterJoin, 
                       earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                       uafBy, k, cw, fw, dw, todo, dj, cj, tries, cur >>

sd3 == /\ pc[Sched] = "sd3"
       /\ pc' = [pc EXCEPT ![Sched] = "sd1"]
       /\ UNCHANGED << alive, state, count, registered, ssRequested, 
                       ssNotifier, ssDestroyed, wst, wcb, wcbRunning, jst, 
                       jdone, closeReturned, assocAfterClose, assocAfterJoin, 
                       earlyJoin, badExpects, terminated, destroyedBy, uaf, 
                       uafBy, stack, k, cw, fw, dw, todo, dj, cj, rj, tries, 
                       cur >>

sched == sd1 \/ sd2 \/ sd3

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == main \/ sched
           \/ (\E self \in ProcSet:  \/ ScopeRequestStop(self)
                                     \/ WorkStopCallback(self) \/ WorkFinish(self)
                                     \/ Disassociate(self) \/ JoinComplete(self)
                                     \/ CompleteReceiver(self))
           \/ (\E self \in Works: work(self))
           \/ (\E self \in ExtraJoiners: joiner(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(main)
           /\ WF_vars(ScopeRequestStop(Main))
           /\ WF_vars(CompleteReceiver(Main))
           /\ WF_vars(WorkStopCallback(Main))
           /\ WF_vars(WorkFinish(Main))
           /\ WF_vars(Disassociate(Main))
           /\ WF_vars(JoinComplete(Main))
        /\ \A self \in Works : /\ WF_vars(work(self))
                               /\ WF_vars(ScopeRequestStop(self))
                               /\ WF_vars(WorkFinish(self))
                               /\ WF_vars(WorkStopCallback(self))
                               /\ WF_vars(Disassociate(self))
                               /\ WF_vars(JoinComplete(self))
                               /\ WF_vars(CompleteReceiver(self))
        /\ \A self \in ExtraJoiners : WF_vars(joiner(self)) /\ WF_vars(CompleteReceiver(self))
        /\ WF_vars(sched) /\ WF_vars(CompleteReceiver(Sched))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* The works that hold an association.
Held == {w \in Works : wst[w] \in {"running", "claimed", "destroyed"}}

TypeOK ==
  /\ state \in States
  /\ count \in 0..MaxAssoc
  /\ registered \subseteq Joiners

\* The count is the number of associations held.
CountMatches == count = Cardinality(Held)

\* Only the open, closed and joining states have associations, and join
\* operations are registered only while the scope is joining.
StateMatches ==
  /\ state \in {"unused", "unused-and-closed", "joined"} => count = 0
  /\ state \in Joining => count > 0 /\ registered # {}
  /\ state \notin Joining => registered = {}

\* disassociate is only called with a positive count.
ExpectsHold == ~badExpects

\* A join receiver is completed at most once.
AtMostOnce == \A j \in Joiners : jdone[j] <= 1

\* When a join receiver is completed, no association is held: every
\* associated operation has been destroyed.
JoinMeansDone == ~earlyJoin

\* Once a join receiver has been completed the scope is joined, and it
\* stays joined.
JoinedIsFinal ==
  /\ (\E j \in Joiners : jst[j] = "completed") => state = "joined"
  /\ ~assocAfterJoin

\* After close has returned, try-associate never makes an association.
CloseIsFinal == ~assocAfterClose

\* The destructor does not call terminate when the scope is destroyed
\* after a join.
NoTerminate == ~terminated

\* The scope is not used after it is destroyed.
NoUseAfterDestroy == ~uaf

\* The scope is not destroyed underneath the thread that is using it.
NoNestedUseAfterDestroy == ~(uaf /\ uafBy = destroyedBy)

\* A state constraint for OutsideStop: do not go on from a use that raced
\* with destruction on another thread.
NoRacingUse == ~(uaf /\ uafBy # destroyedBy)

\* Every started join completes, every associated work finishes, and every
\* call returns.
Finishes ==
  <>[](/\ \A j \in Joiners : jst[j] \in {"idle", "completed"}
       /\ jst[Main] = "completed"
       /\ \A w \in Works : wst[w] \in {"none", "done"}
       /\ \A p \in ProcSet : stack[p] = << >>)

(***************************************************************************)
(* The state changes listed in [exec.counting.scopes.general]/1, and the   *)
(* ones the members' specifications actually make.                         *)
(***************************************************************************)

Overview ==
  { <<"unused", "open">>,                          \* try_associate
    <<"unused", "open-and-joining">>,              \* op started
    <<"open", "open-and-joining">>,
    <<"open", "closed">>,                          \* close
    <<"unused", "unused-and-closed">>,
    <<"open-and-joining", "closed-and-joining">>,
    <<"closed", "closed-and-joining">>,            \* op started
    <<"unused-and-closed", "closed-and-joining">>,
    <<"open-and-joining", "joined">>,              \* count drops to zero
    <<"closed-and-joining", "joined">> }

\* Starting a join when the count is zero goes straight to joined.
Members ==
  (Overview \ { <<"unused", "open-and-joining">>,
                <<"unused-and-closed", "closed-and-joining">> })
    \cup { <<"unused", "joined">>, <<"open", "joined">>,
           <<"closed", "joined">>, <<"unused-and-closed", "joined">> }

MatchesOverview == [][state' = state \/ <<state, state'>> \in Overview]_vars
MatchesMembers == [][state' = state \/ <<state, state'>> \in Members]_vars

=============================================================================
