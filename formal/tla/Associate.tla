----------------------------- MODULE Associate -----------------------------
(***************************************************************************)
(* associate and spawn ([exec.associate], [exec.spawn]).                   *)
(*                                                                         *)
(* Both tie an operation to an async scope through an association. The     *)
(* model follows the exposition-only code: associate-data with its         *)
(* constructors, destructor and release; the op_state of                   *)
(* impls-for<associate_t>; and spawn-state with run and complete.          *)
(*                                                                         *)
(* The scope is reduced to what an association needs. try_associate        *)
(* succeeds unless the scope is closed or joined. The scope becomes joined *)
(* when a join has been started and the last association is released.      *)
(* CountingScope.tla has the scope itself.                                 *)
(*                                                                         *)
(* The scope protects some resources. Its owner destroys them, and the     *)
(* scope, when the join completes. A child operation uses them when it is  *)
(* started, when it completes, and when it is destroyed after having been  *)
(* started. Senders, and operations that were never started, do not.       *)
(*                                                                         *)
(* The threads are:                                                        *)
(*                                                                         *)
(*   User     Mode "associate": makes an associate-sender, may copy it,    *)
(*            may connect it as an rvalue or an lvalue, may start the      *)
(*            operation, and destroys everything it made.                  *)
(*            Mode "spawn": calls spawn.                                   *)
(*   Worker   may complete the child.                                      *)
(*   Closer   may close the scope.                                         *)
(*   Joiner   starts a join, and destroys the resources once joined.       *)
(*                                                                         *)
(* Copying a sender and connecting one may throw.                          *)
(*                                                                         *)
(*   ReleaseFirst      A mutation: the association is released before the  *)
(*                     child operation is destroyed, not after.            *)
(*   DestroyAfterJoin  The user destroys the associate operation state     *)
(*                     only after the scope is joined, as it does when the *)
(*                     operation and the join-sender are children of one   *)
(*                     when_all.                                           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  User, Worker, Closer, Joiner,
  Mode, ReleaseFirst, DestroyAfterJoin

ASSUME
  /\ Cardinality({User, Worker, Closer, Joiner}) = 4
  /\ Mode \in {"associate", "spawn"}
  /\ ReleaseFirst \in BOOLEAN /\ DestroyAfterJoin \in BOOLEAN

\* The associate-data objects: the user's sender, a copy of it, and the
\* temporary that connecting an lvalue makes.
Holders == {"d1", "d2", "tmp"}

Empty == [exists |-> FALSE, engaged |-> FALSE, hasSndr |-> FALSE]

(*--algorithm Associate {
  variables
    \* The scope.
    open = TRUE,
    count = 0,               \* associations that have not been released
    joining = FALSE,
    joined = FALSE,
    resAlive = TRUE,         \* the resources that the scope protects

    \* associate-data objects, and the wrapped senders that exist.
    data = [x \in Holders |-> Empty],
    sndLive = 0,
    pAssoc = FALSE,          \* the pair that release() returned: an engaged
    pRef = FALSE,            \* association, and a sender to destroy

    \* The op_state of associate.
    opMade = FALSE,
    opAssoc = FALSE,
    opStarted = FALSE,

    \* spawn-state.
    stateAlive = FALSE,
    spAssoc = FALSE,

    \* The child operation, in either mode.
    opLive = FALSE,
    child = "idle",          \* "idle", "started", "done"

    \* History.
    completions = << >>,     \* completions of associate's receiver
    userDone = FALSE,
    uaf = FALSE;             \* something was used after it was destroyed

  define {
    CanAssociate == open /\ ~joined
  }

  \* A use of something that must still exist.
  macro Touch(ok) {
    if (~ok) { uaf := TRUE };
  }

  \* An association is released.
  macro Release() {
    if (joining /\ count = 1) { joined := TRUE };
    count := count - 1;
  }

  \* associate-data's copy constructor: assoc from other.assoc.try_associate(),
  \* then, if that is engaged, sndr from other.sndr.
  procedure CopyData(src, dst) {
    cp1: if (data[src].engaged /\ CanAssociate) {
           count := count + 1;
           data[dst] := [exists |-> TRUE, engaged |-> TRUE, hasSndr |-> FALSE];
         } else {
           data[dst] := [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> FALSE];
         };
    cp2: if (data[dst].engaged) {
           either {
             data[dst].hasSndr := TRUE;
             sndLive := sndLive + 1;
           } or {
             \* Copying the sender throws. The assoc member is destroyed.
             data[dst] := Empty;
             Release();
           };
         };
         return;
  }

  \* associate-data's destructor: if (assoc) destroy sndr. Then the assoc
  \* member is destroyed.
  procedure DestroyData(h) {
    dd1: if (data[h].exists) {
           if (data[h].engaged) {
             Touch(data[h].hasSndr);
             sndLive := sndLive - 1;
             Release();
           };
           data[h] := Empty;
         };
         return;
  }

  \* associate-data::release(): the association, and a sender-ref that owns
  \* sndr if the association is engaged.
  procedure ReleaseData(h) {
    rd1: pAssoc := data[h].engaged;
         pRef := data[h].engaged;
         data[h] := [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> FALSE];
         return;
  }

  \* op_state's constructor, from the pair that release() returned.
  procedure MakeOp()
    variable threw = FALSE;
  {
    mo1: if (pAssoc) {
           opAssoc := TRUE;
           either {
             opLive := TRUE;          \* connect succeeds
             opMade := TRUE;
           } or {
             threw := TRUE;           \* connect throws
           };
         } else {
           opMade := TRUE;            \* rcvr = addressof(r)
         };
         pAssoc := FALSE;
    mo2: if (threw) {
           \* The assoc member is destroyed.
           opAssoc := FALSE;
           Release();
         };
    mo3: \* parts.second is destroyed, and the sender with it.
         if (pRef) {
           pRef := FALSE;
           sndLive := sndLive - 1;
         };
         return;
  }

  \* spawn-state::complete()
  procedure SpawnComplete()
    variable local = FALSE;
  {
    k1: \* auto assoc = std::move(this->assoc);
        Touch(stateAlive);
        local := spAssoc;
        spAssoc := FALSE;
    k2: if (ReleaseFirst) {
          if (local) { Release(); local := FALSE };
        } else {
          \* traits::destroy(alloc, this)
          opLive := FALSE;
          Touch(child = "idle" \/ resAlive);
        };
    k3: if (ReleaseFirst) {
          opLive := FALSE;
          Touch(child = "idle" \/ resAlive);
        };
        \* traits::deallocate(alloc, this, 1)
        stateAlive := FALSE;
    k4: \* assoc goes out of scope.
        if (local) { Release() };
        return;
  }

  fair process (user = User)
    variable lv = FALSE;
  {
    u0:  if (Mode = "spawn") { goto p1 };

    \* associate-data(token, sndr): wrap, then try_associate under a guard
    \* that destroys the sender if no association is made.
    u1:  data["d1"] := [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> TRUE];
         sndLive := sndLive + 1;
    u2:  if (CanAssociate) {
           count := count + 1;
           data["d1"].engaged := TRUE;
         } else {
           data["d1"].hasSndr := FALSE;
           sndLive := sndLive - 1;
         };

    \* The user may copy the sender.
    u3:  either { call CopyData("d1", "d2") } or { skip };

    \* The user may connect the sender, as an rvalue or as an lvalue.
    u4:  either {
           call ReleaseData("d1");
         } or {
           lv := TRUE;
           call CopyData("d1", "tmp");
         } or {
           goto u8;
         };
    u5:  if (lv) {
           if (data["tmp"].exists) {
             call ReleaseData("tmp");
           } else {
             goto u8;               \* the copy threw
           };
         };
    u6:  call MakeOp();
    u7:  call DestroyData("tmp");

    \* The senders are destroyed.
    u8:  call DestroyData("d2");
    u9:  call DestroyData("d1");

    \* The user may start the operation: op_state::run().
    u10: if (opMade) {
           either {
             opStarted := TRUE;
             if (opAssoc) {
               child := "started";
               Touch(resAlive);
             } else {
               completions := Append(completions, "stopped");
             };
           } or {
             skip;
           };
         };
    u11: \* The child may complete before start returns.
         if (child = "started") {
           either {
             child := "done";
             Touch(resAlive);
             with (r \in {"value", "stopped"}) {
               completions := Append(completions, r);
             };
           } or {
             skip;
           };
         };

    \* The user destroys the operation state, once it has completed if it
    \* was started: if (assoc) op.~op_t(), then the assoc member.
    u12: await (~opStarted \/ completions # << >>)
               /\ (~DestroyAfterJoin \/ ~opStarted \/ joined);
    u13: if (opMade /\ opAssoc) {
           if (ReleaseFirst) {
             Release();
             opAssoc := FALSE;
           } else {
             opLive := FALSE;
             Touch(~opStarted \/ resAlive);
           };
         };
    u14: if (opMade) {
           if (opAssoc) {
             Release();
             opAssoc := FALSE;
           } else if (opLive) {
             opLive := FALSE;
             Touch(~opStarted \/ resAlive);
           };
           opMade := FALSE;
         };
         goto done;

    \* spawn(sndr, token): allocate and construct spawn-state. op is
    \* connected first, then assoc is initialized. Then run().
    p1:  either {
           stateAlive := TRUE;
           opLive := TRUE;
         } or {
           goto done;               \* allocation or connect throws
         };
    p2:  if (CanAssociate) {
           count := count + 1;
           spAssoc := TRUE;
         };
    p3:  if (spAssoc) {
           child := "started";
           Touch(stateAlive /\ resAlive);
         } else {
           call SpawnComplete();
           goto done;
         };
    p4:  \* The child may complete before start returns.
         either {
           await child = "started";
           child := "done";
           Touch(resAlive);
           call SpawnComplete();
         } or {
           skip;
         };
    done: userDone := TRUE;
  }

  \* The child completes on another thread.
  fair process (worker = Worker)
    variable mine = FALSE;
  {
    w1: await child = "started" \/ (userDone /\ child # "started");
        if (child = "started") {
          child := "done";
          mine := TRUE;
          Touch(resAlive);
          if (Mode = "associate") {
            with (r \in {"value", "stopped"}) {
              completions := Append(completions, r);
            };
          };
        };
    w2: if (mine /\ Mode = "spawn") { call SpawnComplete() };
    w3: skip;
  }

  \* The scope may be closed at any time.
  fair process (closer = Closer) {
    c1: either { open := FALSE } or { skip };
  }

  \* The owner joins the scope, then destroys what it protects.
  fair process (joiner = Joiner) {
    j1: joining := TRUE;
        if (count = 0) { joined := TRUE };
    j2: await joined;
        resAlive := FALSE;
  }
} *)
\* BEGIN TRANSLATION
\* Parameter h of procedure DestroyData at line 128 col 25 changed to h_
CONSTANT defaultInitValue
VARIABLES pc, open, count, joining, joined, resAlive, data, sndLive, pAssoc, 
          pRef, opMade, opAssoc, opStarted, stateAlive, spAssoc, opLive, 
          child, completions, userDone, uaf, stack

(* define statement *)
CanAssociate == open /\ ~joined

VARIABLES src, dst, h_, h, threw, local, lv, mine

vars == << pc, open, count, joining, joined, resAlive, data, sndLive, pAssoc, 
           pRef, opMade, opAssoc, opStarted, stateAlive, spAssoc, opLive, 
           child, completions, userDone, uaf, stack, src, dst, h_, h, threw, 
           local, lv, mine >>

ProcSet == {User} \cup {Worker} \cup {Closer} \cup {Joiner}

Init == (* Global variables *)
        /\ open = TRUE
        /\ count = 0
        /\ joining = FALSE
        /\ joined = FALSE
        /\ resAlive = TRUE
        /\ data = [x \in Holders |-> Empty]
        /\ sndLive = 0
        /\ pAssoc = FALSE
        /\ pRef = FALSE
        /\ opMade = FALSE
        /\ opAssoc = FALSE
        /\ opStarted = FALSE
        /\ stateAlive = FALSE
        /\ spAssoc = FALSE
        /\ opLive = FALSE
        /\ child = "idle"
        /\ completions = << >>
        /\ userDone = FALSE
        /\ uaf = FALSE
        (* Procedure CopyData *)
        /\ src = [ self \in ProcSet |-> defaultInitValue]
        /\ dst = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure DestroyData *)
        /\ h_ = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure ReleaseData *)
        /\ h = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure MakeOp *)
        /\ threw = [ self \in ProcSet |-> FALSE]
        (* Procedure SpawnComplete *)
        /\ local = [ self \in ProcSet |-> FALSE]
        (* Process user *)
        /\ lv = FALSE
        (* Process worker *)
        /\ mine = FALSE
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self = User -> "u0"
                                        [] self = Worker -> "w1"
                                        [] self = Closer -> "c1"
                                        [] self = Joiner -> "j1"]

cp1(self) == /\ pc[self] = "cp1"
             /\ IF data[src[self]].engaged /\ CanAssociate
                   THEN /\ count' = count + 1
                        /\ data' = [data EXCEPT ![dst[self]] = [exists |-> TRUE, engaged |-> TRUE, hasSndr |-> FALSE]]
                   ELSE /\ data' = [data EXCEPT ![dst[self]] = [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> FALSE]]
                        /\ count' = count
             /\ pc' = [pc EXCEPT ![self] = "cp2"]
             /\ UNCHANGED << open, joining, joined, resAlive, sndLive, pAssoc, 
                             pRef, opMade, opAssoc, opStarted, stateAlive, 
                             spAssoc, opLive, child, completions, userDone, 
                             uaf, stack, src, dst, h_, h, threw, local, lv, 
                             mine >>

cp2(self) == /\ pc[self] = "cp2"
             /\ IF data[dst[self]].engaged
                   THEN /\ \/ /\ data' = [data EXCEPT ![dst[self]].hasSndr = TRUE]
                              /\ sndLive' = sndLive + 1
                              /\ UNCHANGED <<count, joined>>
                           \/ /\ data' = [data EXCEPT ![dst[self]] = Empty]
                              /\ IF joining /\ count = 1
                                    THEN /\ joined' = TRUE
                                    ELSE /\ TRUE
                                         /\ UNCHANGED joined
                              /\ count' = count - 1
                              /\ UNCHANGED sndLive
                   ELSE /\ TRUE
                        /\ UNCHANGED << count, joined, data, sndLive >>
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ src' = [src EXCEPT ![self] = Head(stack[self]).src]
             /\ dst' = [dst EXCEPT ![self] = Head(stack[self]).dst]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << open, joining, resAlive, pAssoc, pRef, opMade, 
                             opAssoc, opStarted, stateAlive, spAssoc, opLive, 
                             child, completions, userDone, uaf, h_, h, threw, 
                             local, lv, mine >>

CopyData(self) == cp1(self) \/ cp2(self)

dd1(self) == /\ pc[self] = "dd1"
             /\ IF data[h_[self]].exists
                   THEN /\ IF data[h_[self]].engaged
                              THEN /\ IF ~(data[h_[self]].hasSndr)
                                         THEN /\ uaf' = TRUE
                                         ELSE /\ TRUE
                                              /\ uaf' = uaf
                                   /\ sndLive' = sndLive - 1
                                   /\ IF joining /\ count = 1
                                         THEN /\ joined' = TRUE
                                         ELSE /\ TRUE
                                              /\ UNCHANGED joined
                                   /\ count' = count - 1
                              ELSE /\ TRUE
                                   /\ UNCHANGED << count, joined, sndLive, uaf >>
                        /\ data' = [data EXCEPT ![h_[self]] = Empty]
                   ELSE /\ TRUE
                        /\ UNCHANGED << count, joined, data, sndLive, uaf >>
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ h_' = [h_ EXCEPT ![self] = Head(stack[self]).h_]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << open, joining, resAlive, pAssoc, pRef, opMade, 
                             opAssoc, opStarted, stateAlive, spAssoc, opLive, 
                             child, completions, userDone, src, dst, h, threw, 
                             local, lv, mine >>

DestroyData(self) == dd1(self)

rd1(self) == /\ pc[self] = "rd1"
             /\ pAssoc' = data[h[self]].engaged
             /\ pRef' = data[h[self]].engaged
             /\ data' = [data EXCEPT ![h[self]] = [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> FALSE]]
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ h' = [h EXCEPT ![self] = Head(stack[self]).h]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << open, count, joining, joined, resAlive, sndLive, 
                             opMade, opAssoc, opStarted, stateAlive, spAssoc, 
                             opLive, child, completions, userDone, uaf, src, 
                             dst, h_, threw, local, lv, mine >>

ReleaseData(self) == rd1(self)

mo1(self) == /\ pc[self] = "mo1"
             /\ IF pAssoc
                   THEN /\ opAssoc' = TRUE
                        /\ \/ /\ opLive' = TRUE
                              /\ opMade' = TRUE
                              /\ threw' = threw
                           \/ /\ threw' = [threw EXCEPT ![self] = TRUE]
                              /\ UNCHANGED <<opMade, opLive>>
                   ELSE /\ opMade' = TRUE
                        /\ UNCHANGED << opAssoc, opLive, threw >>
             /\ pAssoc' = FALSE
             /\ pc' = [pc EXCEPT ![self] = "mo2"]
             /\ UNCHANGED << open, count, joining, joined, resAlive, data, 
                             sndLive, pRef, opStarted, stateAlive, spAssoc, 
                             child, completions, userDone, uaf, stack, src, 
                             dst, h_, h, local, lv, mine >>

mo2(self) == /\ pc[self] = "mo2"
             /\ IF threw[self]
                   THEN /\ opAssoc' = FALSE
                        /\ IF joining /\ count = 1
                              THEN /\ joined' = TRUE
                              ELSE /\ TRUE
                                   /\ UNCHANGED joined
                        /\ count' = count - 1
                   ELSE /\ TRUE
                        /\ UNCHANGED << count, joined, opAssoc >>
             /\ pc' = [pc EXCEPT ![self] = "mo3"]
             /\ UNCHANGED << open, joining, resAlive, data, sndLive, pAssoc, 
                             pRef, opMade, opStarted, stateAlive, spAssoc, 
                             opLive, child, completions, userDone, uaf, stack, 
                             src, dst, h_, h, threw, local, lv, mine >>

mo3(self) == /\ pc[self] = "mo3"
             /\ IF pRef
                   THEN /\ pRef' = FALSE
                        /\ sndLive' = sndLive - 1
                   ELSE /\ TRUE
                        /\ UNCHANGED << sndLive, pRef >>
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ threw' = [threw EXCEPT ![self] = Head(stack[self]).threw]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << open, count, joining, joined, resAlive, data, 
                             pAssoc, opMade, opAssoc, opStarted, stateAlive, 
                             spAssoc, opLive, child, completions, userDone, 
                             uaf, src, dst, h_, h, local, lv, mine >>

MakeOp(self) == mo1(self) \/ mo2(self) \/ mo3(self)

k1(self) == /\ pc[self] = "k1"
            /\ IF ~stateAlive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ local' = [local EXCEPT ![self] = spAssoc]
            /\ spAssoc' = FALSE
            /\ pc' = [pc EXCEPT ![self] = "k2"]
            /\ UNCHANGED << open, count, joining, joined, resAlive, data, 
                            sndLive, pAssoc, pRef, opMade, opAssoc, opStarted, 
                            stateAlive, opLive, child, completions, userDone, 
                            stack, src, dst, h_, h, threw, lv, mine >>

k2(self) == /\ pc[self] = "k2"
            /\ IF ReleaseFirst
                  THEN /\ IF local[self]
                             THEN /\ IF joining /\ count = 1
                                        THEN /\ joined' = TRUE
                                        ELSE /\ TRUE
                                             /\ UNCHANGED joined
                                  /\ count' = count - 1
                                  /\ local' = [local EXCEPT ![self] = FALSE]
                             ELSE /\ TRUE
                                  /\ UNCHANGED << count, joined, local >>
                       /\ UNCHANGED << opLive, uaf >>
                  ELSE /\ opLive' = FALSE
                       /\ IF ~(child = "idle" \/ resAlive)
                             THEN /\ uaf' = TRUE
                             ELSE /\ TRUE
                                  /\ uaf' = uaf
                       /\ UNCHANGED << count, joined, local >>
            /\ pc' = [pc EXCEPT ![self] = "k3"]
            /\ UNCHANGED << open, joining, resAlive, data, sndLive, pAssoc, 
                            pRef, opMade, opAssoc, opStarted, stateAlive, 
                            spAssoc, child, completions, userDone, stack, src, 
                            dst, h_, h, threw, lv, mine >>

k3(self) == /\ pc[self] = "k3"
            /\ IF ReleaseFirst
                  THEN /\ opLive' = FALSE
                       /\ IF ~(child = "idle" \/ resAlive)
                             THEN /\ uaf' = TRUE
                             ELSE /\ TRUE
                                  /\ uaf' = uaf
                  ELSE /\ TRUE
                       /\ UNCHANGED << opLive, uaf >>
            /\ stateAlive' = FALSE
            /\ pc' = [pc EXCEPT ![self] = "k4"]
            /\ UNCHANGED << open, count, joining, joined, resAlive, data, 
                            sndLive, pAssoc, pRef, opMade, opAssoc, opStarted, 
                            spAssoc, child, completions, userDone, stack, src, 
                            dst, h_, h, threw, local, lv, mine >>

k4(self) == /\ pc[self] = "k4"
            /\ IF local[self]
                  THEN /\ IF joining /\ count = 1
                             THEN /\ joined' = TRUE
                             ELSE /\ TRUE
                                  /\ UNCHANGED joined
                       /\ count' = count - 1
                  ELSE /\ TRUE
                       /\ UNCHANGED << count, joined >>
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ local' = [local EXCEPT ![self] = Head(stack[self]).local]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << open, joining, resAlive, data, sndLive, pAssoc, 
                            pRef, opMade, opAssoc, opStarted, stateAlive, 
                            spAssoc, opLive, child, completions, userDone, uaf, 
                            src, dst, h_, h, threw, lv, mine >>

SpawnComplete(self) == k1(self) \/ k2(self) \/ k3(self) \/ k4(self)

u0 == /\ pc[User] = "u0"
      /\ IF Mode = "spawn"
            THEN /\ pc' = [pc EXCEPT ![User] = "p1"]
            ELSE /\ pc' = [pc EXCEPT ![User] = "u1"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, 
                      stack, src, dst, h_, h, threw, local, lv, mine >>

u1 == /\ pc[User] = "u1"
      /\ data' = [data EXCEPT !["d1"] = [exists |-> TRUE, engaged |-> FALSE, hasSndr |-> TRUE]]
      /\ sndLive' = sndLive + 1
      /\ pc' = [pc EXCEPT ![User] = "u2"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, pAssoc, pRef, 
                      opMade, opAssoc, opStarted, stateAlive, spAssoc, opLive, 
                      child, completions, userDone, uaf, stack, src, dst, h_, 
                      h, threw, local, lv, mine >>

u2 == /\ pc[User] = "u2"
      /\ IF CanAssociate
            THEN /\ count' = count + 1
                 /\ data' = [data EXCEPT !["d1"].engaged = TRUE]
                 /\ UNCHANGED sndLive
            ELSE /\ data' = [data EXCEPT !["d1"].hasSndr = FALSE]
                 /\ sndLive' = sndLive - 1
                 /\ count' = count
      /\ pc' = [pc EXCEPT ![User] = "u3"]
      /\ UNCHANGED << open, joining, joined, resAlive, pAssoc, pRef, opMade, 
                      opAssoc, opStarted, stateAlive, spAssoc, opLive, child, 
                      completions, userDone, uaf, stack, src, dst, h_, h, 
                      threw, local, lv, mine >>

u3 == /\ pc[User] = "u3"
      /\ \/ /\ /\ dst' = [dst EXCEPT ![User] = "d2"]
               /\ src' = [src EXCEPT ![User] = "d1"]
               /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "CopyData",
                                                        pc        |->  "u4",
                                                        src       |->  src[User],
                                                        dst       |->  dst[User] ] >>
                                                    \o stack[User]]
            /\ pc' = [pc EXCEPT ![User] = "cp1"]
         \/ /\ TRUE
            /\ pc' = [pc EXCEPT ![User] = "u4"]
            /\ UNCHANGED <<stack, src, dst>>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, h_, 
                      h, threw, local, lv, mine >>

u4 == /\ pc[User] = "u4"
      /\ \/ /\ /\ h' = [h EXCEPT ![User] = "d1"]
               /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "ReleaseData",
                                                        pc        |->  "u5",
                                                        h         |->  h[User] ] >>
                                                    \o stack[User]]
            /\ pc' = [pc EXCEPT ![User] = "rd1"]
            /\ UNCHANGED <<src, dst, lv>>
         \/ /\ lv' = TRUE
            /\ /\ dst' = [dst EXCEPT ![User] = "tmp"]
               /\ src' = [src EXCEPT ![User] = "d1"]
               /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "CopyData",
                                                        pc        |->  "u5",
                                                        src       |->  src[User],
                                                        dst       |->  dst[User] ] >>
                                                    \o stack[User]]
            /\ pc' = [pc EXCEPT ![User] = "cp1"]
            /\ h' = h
         \/ /\ pc' = [pc EXCEPT ![User] = "u8"]
            /\ UNCHANGED <<stack, src, dst, h, lv>>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, h_, 
                      threw, local, mine >>

u5 == /\ pc[User] = "u5"
      /\ IF lv
            THEN /\ IF data["tmp"].exists
                       THEN /\ /\ h' = [h EXCEPT ![User] = "tmp"]
                               /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "ReleaseData",
                                                                        pc        |->  "u6",
                                                                        h         |->  h[User] ] >>
                                                                    \o stack[User]]
                            /\ pc' = [pc EXCEPT ![User] = "rd1"]
                       ELSE /\ pc' = [pc EXCEPT ![User] = "u8"]
                            /\ UNCHANGED << stack, h >>
            ELSE /\ pc' = [pc EXCEPT ![User] = "u6"]
                 /\ UNCHANGED << stack, h >>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h_, threw, local, lv, mine >>

u6 == /\ pc[User] = "u6"
      /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "MakeOp",
                                               pc        |->  "u7",
                                               threw     |->  threw[User] ] >>
                                           \o stack[User]]
      /\ threw' = [threw EXCEPT ![User] = FALSE]
      /\ pc' = [pc EXCEPT ![User] = "mo1"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h_, h, local, lv, mine >>

u7 == /\ pc[User] = "u7"
      /\ /\ h_' = [h_ EXCEPT ![User] = "tmp"]
         /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "DestroyData",
                                                  pc        |->  "u8",
                                                  h_        |->  h_[User] ] >>
                                              \o stack[User]]
      /\ pc' = [pc EXCEPT ![User] = "dd1"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h, threw, local, lv, mine >>

u8 == /\ pc[User] = "u8"
      /\ /\ h_' = [h_ EXCEPT ![User] = "d2"]
         /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "DestroyData",
                                                  pc        |->  "u9",
                                                  h_        |->  h_[User] ] >>
                                              \o stack[User]]
      /\ pc' = [pc EXCEPT ![User] = "dd1"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h, threw, local, lv, mine >>

u9 == /\ pc[User] = "u9"
      /\ /\ h_' = [h_ EXCEPT ![User] = "d1"]
         /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "DestroyData",
                                                  pc        |->  "u10",
                                                  h_        |->  h_[User] ] >>
                                              \o stack[User]]
      /\ pc' = [pc EXCEPT ![User] = "dd1"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h, threw, local, lv, mine >>

u10 == /\ pc[User] = "u10"
       /\ IF opMade
             THEN /\ \/ /\ opStarted' = TRUE
                        /\ IF opAssoc
                              THEN /\ child' = "started"
                                   /\ IF ~resAlive
                                         THEN /\ uaf' = TRUE
                                         ELSE /\ TRUE
                                              /\ uaf' = uaf
                                   /\ UNCHANGED completions
                              ELSE /\ completions' = Append(completions, "stopped")
                                   /\ UNCHANGED << child, uaf >>
                     \/ /\ TRUE
                        /\ UNCHANGED <<opStarted, child, completions, uaf>>
             ELSE /\ TRUE
                  /\ UNCHANGED << opStarted, child, completions, uaf >>
       /\ pc' = [pc EXCEPT ![User] = "u11"]
       /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                       pAssoc, pRef, opMade, opAssoc, stateAlive, spAssoc, 
                       opLive, userDone, stack, src, dst, h_, h, threw, local, 
                       lv, mine >>

u11 == /\ pc[User] = "u11"
       /\ IF child = "started"
             THEN /\ \/ /\ child' = "done"
                        /\ IF ~resAlive
                              THEN /\ uaf' = TRUE
                              ELSE /\ TRUE
                                   /\ uaf' = uaf
                        /\ \E r \in {"value", "stopped"}:
                             completions' = Append(completions, r)
                     \/ /\ TRUE
                        /\ UNCHANGED <<child, completions, uaf>>
             ELSE /\ TRUE
                  /\ UNCHANGED << child, completions, uaf >>
       /\ pc' = [pc EXCEPT ![User] = "u12"]
       /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                       pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                       spAssoc, opLive, userDone, stack, src, dst, h_, h, 
                       threw, local, lv, mine >>

u12 == /\ pc[User] = "u12"
       /\ (~opStarted \/ completions # << >>)
          /\ (~DestroyAfterJoin \/ ~opStarted \/ joined)
       /\ pc' = [pc EXCEPT ![User] = "u13"]
       /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                       pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                       spAssoc, opLive, child, completions, userDone, uaf, 
                       stack, src, dst, h_, h, threw, local, lv, mine >>

u13 == /\ pc[User] = "u13"
       /\ IF opMade /\ opAssoc
             THEN /\ IF ReleaseFirst
                        THEN /\ IF joining /\ count = 1
                                   THEN /\ joined' = TRUE
                                   ELSE /\ TRUE
                                        /\ UNCHANGED joined
                             /\ count' = count - 1
                             /\ opAssoc' = FALSE
                             /\ UNCHANGED << opLive, uaf >>
                        ELSE /\ opLive' = FALSE
                             /\ IF ~(~opStarted \/ resAlive)
                                   THEN /\ uaf' = TRUE
                                   ELSE /\ TRUE
                                        /\ uaf' = uaf
                             /\ UNCHANGED << count, joined, opAssoc >>
             ELSE /\ TRUE
                  /\ UNCHANGED << count, joined, opAssoc, opLive, uaf >>
       /\ pc' = [pc EXCEPT ![User] = "u14"]
       /\ UNCHANGED << open, joining, resAlive, data, sndLive, pAssoc, pRef, 
                       opMade, opStarted, stateAlive, spAssoc, child, 
                       completions, userDone, stack, src, dst, h_, h, threw, 
                       local, lv, mine >>

u14 == /\ pc[User] = "u14"
       /\ IF opMade
             THEN /\ IF opAssoc
                        THEN /\ IF joining /\ count = 1
                                   THEN /\ joined' = TRUE
                                   ELSE /\ TRUE
                                        /\ UNCHANGED joined
                             /\ count' = count - 1
                             /\ opAssoc' = FALSE
                             /\ UNCHANGED << opLive, uaf >>
                        ELSE /\ IF opLive
                                   THEN /\ opLive' = FALSE
                                        /\ IF ~(~opStarted \/ resAlive)
                                              THEN /\ uaf' = TRUE
                                              ELSE /\ TRUE
                                                   /\ uaf' = uaf
                                   ELSE /\ TRUE
                                        /\ UNCHANGED << opLive, uaf >>
                             /\ UNCHANGED << count, joined, opAssoc >>
                  /\ opMade' = FALSE
             ELSE /\ TRUE
                  /\ UNCHANGED << count, joined, opMade, opAssoc, opLive, uaf >>
       /\ pc' = [pc EXCEPT ![User] = "done"]
       /\ UNCHANGED << open, joining, resAlive, data, sndLive, pAssoc, pRef, 
                       opStarted, stateAlive, spAssoc, child, completions, 
                       userDone, stack, src, dst, h_, h, threw, local, lv, 
                       mine >>

p1 == /\ pc[User] = "p1"
      /\ \/ /\ stateAlive' = TRUE
            /\ opLive' = TRUE
            /\ pc' = [pc EXCEPT ![User] = "p2"]
         \/ /\ pc' = [pc EXCEPT ![User] = "done"]
            /\ UNCHANGED <<stateAlive, opLive>>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, spAssoc, child, 
                      completions, userDone, uaf, stack, src, dst, h_, h, 
                      threw, local, lv, mine >>

p2 == /\ pc[User] = "p2"
      /\ IF CanAssociate
            THEN /\ count' = count + 1
                 /\ spAssoc' = TRUE
            ELSE /\ TRUE
                 /\ UNCHANGED << count, spAssoc >>
      /\ pc' = [pc EXCEPT ![User] = "p3"]
      /\ UNCHANGED << open, joining, joined, resAlive, data, sndLive, pAssoc, 
                      pRef, opMade, opAssoc, opStarted, stateAlive, opLive, 
                      child, completions, userDone, uaf, stack, src, dst, h_, 
                      h, threw, local, lv, mine >>

p3 == /\ pc[User] = "p3"
      /\ IF spAssoc
            THEN /\ child' = "started"
                 /\ IF ~(stateAlive /\ resAlive)
                       THEN /\ uaf' = TRUE
                       ELSE /\ TRUE
                            /\ uaf' = uaf
                 /\ pc' = [pc EXCEPT ![User] = "p4"]
                 /\ UNCHANGED << stack, local >>
            ELSE /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "SpawnComplete",
                                                          pc        |->  "done",
                                                          local     |->  local[User] ] >>
                                                      \o stack[User]]
                 /\ local' = [local EXCEPT ![User] = FALSE]
                 /\ pc' = [pc EXCEPT ![User] = "k1"]
                 /\ UNCHANGED << child, uaf >>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, completions, userDone, src, dst, h_, h, 
                      threw, lv, mine >>

p4 == /\ pc[User] = "p4"
      /\ \/ /\ child = "started"
            /\ child' = "done"
            /\ IF ~resAlive
                  THEN /\ uaf' = TRUE
                  ELSE /\ TRUE
                       /\ uaf' = uaf
            /\ stack' = [stack EXCEPT ![User] = << [ procedure |->  "SpawnComplete",
                                                     pc        |->  "done",
                                                     local     |->  local[User] ] >>
                                                 \o stack[User]]
            /\ local' = [local EXCEPT ![User] = FALSE]
            /\ pc' = [pc EXCEPT ![User] = "k1"]
         \/ /\ TRUE
            /\ pc' = [pc EXCEPT ![User] = "done"]
            /\ UNCHANGED <<child, uaf, stack, local>>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, completions, userDone, src, dst, h_, h, 
                      threw, lv, mine >>

done == /\ pc[User] = "done"
        /\ userDone' = TRUE
        /\ pc' = [pc EXCEPT ![User] = "Done"]
        /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                        pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                        spAssoc, opLive, child, completions, uaf, stack, src, 
                        dst, h_, h, threw, local, lv, mine >>

user == u0 \/ u1 \/ u2 \/ u3 \/ u4 \/ u5 \/ u6 \/ u7 \/ u8 \/ u9 \/ u10
           \/ u11 \/ u12 \/ u13 \/ u14 \/ p1 \/ p2 \/ p3 \/ p4 \/ done

w1 == /\ pc[Worker] = "w1"
      /\ child = "started" \/ (userDone /\ child # "started")
      /\ IF child = "started"
            THEN /\ child' = "done"
                 /\ mine' = TRUE
                 /\ IF ~resAlive
                       THEN /\ uaf' = TRUE
                       ELSE /\ TRUE
                            /\ uaf' = uaf
                 /\ IF Mode = "associate"
                       THEN /\ \E r \in {"value", "stopped"}:
                                 completions' = Append(completions, r)
                       ELSE /\ TRUE
                            /\ UNCHANGED completions
            ELSE /\ TRUE
                 /\ UNCHANGED << child, completions, uaf, mine >>
      /\ pc' = [pc EXCEPT ![Worker] = "w2"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, userDone, stack, src, dst, h_, h, threw, 
                      local, lv >>

w2 == /\ pc[Worker] = "w2"
      /\ IF mine /\ Mode = "spawn"
            THEN /\ stack' = [stack EXCEPT ![Worker] = << [ procedure |->  "SpawnComplete",
                                                            pc        |->  "w3",
                                                            local     |->  local[Worker] ] >>
                                                        \o stack[Worker]]
                 /\ local' = [local EXCEPT ![Worker] = FALSE]
                 /\ pc' = [pc EXCEPT ![Worker] = "k1"]
            ELSE /\ pc' = [pc EXCEPT ![Worker] = "w3"]
                 /\ UNCHANGED << stack, local >>
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, src, 
                      dst, h_, h, threw, lv, mine >>

w3 == /\ pc[Worker] = "w3"
      /\ TRUE
      /\ pc' = [pc EXCEPT ![Worker] = "Done"]
      /\ UNCHANGED << open, count, joining, joined, resAlive, data, sndLive, 
                      pAssoc, pRef, opMade, opAssoc, opStarted, stateAlive, 
                      spAssoc, opLive, child, completions, userDone, uaf, 
                      stack, src, dst, h_, h, threw, local, lv, mine >>

worker == w1 \/ w2 \/ w3

c1 == /\ pc[Closer] = "c1"
      /\ \/ /\ open' = FALSE
         \/ /\ TRUE
            /\ open' = open
      /\ pc' = [pc EXCEPT ![Closer] = "Done"]
      /\ UNCHANGED << count, joining, joined, resAlive, data, sndLive, pAssoc, 
                      pRef, opMade, opAssoc, opStarted, stateAlive, spAssoc, 
                      opLive, child, completions, userDone, uaf, stack, src, 
                      dst, h_, h, threw, local, lv, mine >>

closer == c1

j1 == /\ pc[Joiner] = "j1"
      /\ joining' = TRUE
      /\ IF count = 0
            THEN /\ joined' = TRUE
            ELSE /\ TRUE
                 /\ UNCHANGED joined
      /\ pc' = [pc EXCEPT ![Joiner] = "j2"]
      /\ UNCHANGED << open, count, resAlive, data, sndLive, pAssoc, pRef, 
                      opMade, opAssoc, opStarted, stateAlive, spAssoc, opLive, 
                      child, completions, userDone, uaf, stack, src, dst, h_, 
                      h, threw, local, lv, mine >>

j2 == /\ pc[Joiner] = "j2"
      /\ joined
      /\ resAlive' = FALSE
      /\ pc' = [pc EXCEPT ![Joiner] = "Done"]
      /\ UNCHANGED << open, count, joining, joined, data, sndLive, pAssoc, 
                      pRef, opMade, opAssoc, opStarted, stateAlive, spAssoc, 
                      opLive, child, completions, userDone, uaf, stack, src, 
                      dst, h_, h, threw, local, lv, mine >>

joiner == j1 \/ j2

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == user \/ worker \/ closer \/ joiner
           \/ (\E self \in ProcSet:  \/ CopyData(self) \/ DestroyData(self)
                                     \/ ReleaseData(self) \/ MakeOp(self)
                                     \/ SpawnComplete(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ /\ WF_vars(user)
           /\ WF_vars(CopyData(User))
           /\ WF_vars(ReleaseData(User))
           /\ WF_vars(MakeOp(User))
           /\ WF_vars(DestroyData(User))
           /\ WF_vars(SpawnComplete(User))
        /\ WF_vars(worker) /\ WF_vars(SpawnComplete(Worker))
        /\ WF_vars(closer)
        /\ WF_vars(joiner)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

B(x) == IF x THEN 1 ELSE 0

\* Every association that has not been released has exactly one owner.
CountMatches ==
  count = Cardinality({x \in Holders : data[x].engaged})
          + B(pAssoc) + B(opAssoc) + B(spAssoc)
          + Cardinality({p \in ProcSet : local[p]})

\* Every wrapped sender that exists has exactly one owner.
SendersMatch ==
  sndLive = Cardinality({x \in Holders : data[x].hasSndr}) + B(pRef)

\* The receiver is completed at most once.
AtMostOnce == Len(completions) <= 1

\* Nothing is used after it has been destroyed.
NoUseAfterDestroy == ~uaf

\* Once the scope is joined, no operation that was started still exists.
JoinedMeansIdle == joined => ~(opLive /\ child # "idle")

AllDone == \A p \in ProcSet : pc[p] = "Done"

\* In the end nothing is left: no association, sender, operation or
\* allocation.
Balanced ==
  AllDone => /\ count = 0
             /\ sndLive = 0
             /\ ~opLive
             /\ ~stateAlive
             /\ \A x \in Holders : data[x] = Empty

\* Every thread returns. In particular the join completes.
Finishes == <>AllDone
=============================================================================
