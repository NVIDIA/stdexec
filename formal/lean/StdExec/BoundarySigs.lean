import StdExec.StatedSigs

/-!
# Signatures across a boundary

Three places where completion signatures are carried from one sender, or
from something that is not a sender, to another:

* **`spawn_future`** (`[exec.spawn.future]`): the spawned sender's results
  are stored and sent again by the sender `spawn_future` returns;
* **an awaitable used as a sender** (`[exec.getcomplsigs]`/3,
  `[exec.connect]`/5): its signatures are stated, and *`connect-awaitable`*
  is the operation;
* **a sender used as an awaitable** (`[exec.as.awaitable]`): what
  `co_await` yields is *`single-sender-value-type`*.

## Baseline

The draft as amended by the resolutions already filed, in particular
`MATCHING-SIG` with one signature per class (#394) and signatures without an
environment computed conservatively (#395). #356, which makes `spawn_future`
ask for the spawned sender's signatures in `env<>`, is already in the draft.

## Results

* `spawn_future` asks for the spawned sender's signatures in `env<>` and
  connects it to a receiver whose environment is `env<>`: the two agree, and
  every stored result is sent again as an rvalue of the decayed type
  (`futureOps`).
* The returned sender names `set_error(rcvr, current_exception())` exactly
  when constructing the stop callback of the *receiver's* stop token can
  throw. Its *`check-types`* is the default one and it has no children, so it
  is not a dependent sender, and without an environment it answers for
  `never_stop_token`. For a token whose callback construction can throw the
  superset rule fails (`spawnFuture_not_sup`); it holds when the answer does
  not depend on the token (`spawnFuture_sup_of_const`).
* An awaitable's stated signatures and *`connect-awaitable`* agree for a
  `void`, prvalue, lvalue and rvalue result (`awaitable_covers`,
  `awaitable_exact`).
* A sender awaited through *`sender-awaitable`* yields a prvalue of the
  decayed value type. So a reference does not survive the trip from
  awaitable to sender and back (`exRoundTrip_ref`), nor from a `task<T&>` to
  the task that awaits it (`exTaskRef`). `task` sends every awaited sender
  through `affine` unless its scheduler type is `inline_scheduler`, so there
  `co_await` of an awaitable that yields `int&` yields `int`.
* A task awaiting a task: the inner task's stated signatures, through
  `affine`, give the single value type the outer `co_await` needs
  (`exTaskInTask`).

## Limits

`spawn_future` itself (the call, as opposed to the sender it returns) is not
modeled: `sigs` is the spawned sender's signatures in `env<>`, given. The
promise types are not modeled: `get_completion_signatures` uses
*`env-promise`* and `connect` uses *`connect-awaitable-promise`*, and an
awaitable whose result type depends on the promise type could tell them
apart. `as_awaitable`'s order of alternatives and
`get_await_completion_adaptor` are not modeled.
-/

namespace StdExec
namespace CS

variable {T E : Type}

/-! ### `spawn_future` -/

section SpawnFuture

variable (ti : TyInfo T)

/-- **`[exec.spawn.future]`/5, /11, /15.** What the sender returned by
`spawn_future` names, for a spawned sender with signatures `sigs` in `env<>`:
`set_stopped`; every result from the variant, as rvalues of the decayed
types; `exception_ptr` from the variant if some decay-copy can throw; and
`set_error(rcvr, current_exception())` if constructing the stop callback can
throw. -/
def futureOps (cbThrows : Bool) (sigs : List (Op T)) : List (Op T) :=
  .stopped :: sigs.map stored ++
    (if sigs.all (nothrowOp ti) then [] else [.error ⟨ti.exn, .rref⟩]) ++
    (if cbThrows then [.error ⟨ti.exn, .val⟩] else [])

/-- The sender `spawn_future` returns: a *`basic-sender`* with the default
*`check-types`* and no children. `cbThrows e` is whether constructing a stop
callback for `e`'s stop token is potentially-throwing. -/
def St.spawnFuture (env0 : E) (cbThrows : E → Bool) (sigs : List (Op T)) :
    St E T :=
  .basic env0 (fun _ => .ok) (fun e => futureOps ti (cbThrows e) sigs)

/-- If the answer does not depend on the stop token, the superset rule
holds. -/
theorem spawnFuture_sup_of_const {env0 : E} {cbThrows : E → Bool}
    (sigs : List (Op T)) (h : ∀ e, cbThrows e = cbThrows env0) :
    (St.spawnFuture ti env0 cbThrows sigs).Sup := by
  intro ops0 h0 e
  simp only [St.spawnFuture, St.basic, Ans.sigs.injEq] at h0
  subst h0
  refine ⟨_, rfl, ?_⟩
  show Sub (futureOps ti (cbThrows e) sigs) (futureOps ti (cbThrows env0) sigs)
  rw [h e]
  exact Sub.refl _

/-- **Otherwise it can fail:** the spawned sender has no error completion
and nothing that throws when copied, `env<>`'s callback cannot throw, and
some environment's can. -/
theorem spawnFuture_not_sup {env0 e : E} {cbThrows : E → Bool}
    {sigs : List (Op T)} (h0 : cbThrows env0 = false)
    (he : cbThrows e = true) (hn : sigs.all (nothrowOp ti) = true)
    (hx : ∀ o, o ∈ sigs → o.tag ≠ .error) :
    ¬ (St.spawnFuture ti env0 cbThrows sigs).Sup := by
  intro h
  obtain ⟨opsE, hw, hs⟩ := h _ rfl e
  simp only [St.spawnFuture, St.basic, Option.some.injEq] at hw
  subst hw
  obtain ⟨o', ho', hm⟩ := hs (.error ⟨ti.exn, .val⟩)
    (by simp [futureOps, he])
  have ht : o'.tag = .error := by rw [← hm.tag]; rfl
  simp only [futureOps, h0, hn, ↓reduceIte, Bool.false_eq_true,
    List.append_nil, List.mem_cons, List.mem_map] at ho'
  rcases ho' with rfl | ⟨o, ho, rfl⟩
  · simp [Op.tag] at ht
  · rw [stored, Op.tag_map] at ht
    exact hx o ho ht

end SpawnFuture

/-! ### An awaitable as a sender -/

/-- `SET-VALUE-SIG(V)`; `none` is `void`. -/
def setValueSig (v : Option (QT T)) : Op T := .value v.toList

/-- **`[exec.getcomplsigs]`/3, `[exec.connect]`/5.** The signatures of an
awaitable whose `await_resume` has type `v`. -/
def awaitableSigs (exn : T) (v : Option (QT T)) : List (Op T) :=
  [setValueSig v, .error ⟨exn, .val⟩, .stopped]

/-- **`[exec.connect]`/5.** What *`connect-awaitable`* names. The result of
`co_await` reaches `set_value` through `std::forward<Ts>(as)...`, so a
prvalue arrives as an xvalue; `ep` is moved; `unhandled_stopped` calls
`set_stopped`. -/
def awaitableOps (exn : T) (v : Option (QT T)) : List (Op T) :=
  [.value (v.toList.map QT.norm), .error ⟨exn, .rref⟩, .stopped]

private theorem setValue_matching (v : Option (QT T)) :
    Matching (Completion.value (v.toList.map QT.norm) : Op T)
      (setValueSig v) := by
  cases v with
  | none => rfl
  | some q =>
    obtain ⟨b, r⟩ := q
    cases r <;> rfl

/-- Every completion function it names has a matching signature. -/
theorem awaitable_covers (exn : T) (v : Option (QT T)) :
    Covers (awaitableSigs exn v) (awaitableOps exn v) := by
  intro o ho
  simp only [awaitableOps, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl | rfl | rfl
  · exact ⟨setValueSig v, by simp [awaitableSigs], setValue_matching v⟩
  · exact ⟨.error ⟨exn, .val⟩, by simp [awaitableSigs], rfl⟩
  · exact ⟨.stopped, by simp [awaitableSigs], rfl⟩

/-- And every signature is one it names. -/
theorem awaitable_exact (exn : T) (v : Option (QT T)) :
    Sub (awaitableSigs exn v) (awaitableOps exn v) := by
  intro o ho
  simp only [awaitableSigs, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl | rfl | rfl
  · exact ⟨.value (v.toList.map QT.norm), by simp [awaitableOps],
      (setValue_matching v).symm⟩
  · exact ⟨.error ⟨exn, .rref⟩, by simp [awaitableOps], rfl⟩
  · exact ⟨.stopped, by simp [awaitableOps], rfl⟩

/-- The awaitable as a sender. It is not a dependent sender. -/
def St.awaitable (exn : T) (v : Option (QT T)) : St E T :=
  .stated (.sigs (awaitableSigs exn v)) (fun _ => awaitableSigs exn v)

/-! ### A sender as an awaitable -/

section AsAwaitable

variable [DecidableEq T] (tc : TyCon T)

/-- **`[exec.as.awaitable]`/2, /6.** What `co_await` yields through
*`sender-awaitable`* for a sender with signatures `ops` in the promise's
environment: nothing if *`single-sender-value-type`* is ill-formed, `void`,
or a prvalue of that type. -/
def awaitResult (ops : List (Op T)) : Option (Option (QT T)) :=
  match singleValue tc ops with
  | .ill => none
  | .void => some none
  | .ty t => some (some ⟨t, .val⟩)

end AsAwaitable

/-! ### Examples -/

/-- A spawned `just(0)`, with a receiver whose stop token's callback
construction can throw exactly when its environment says so. -/
def exFuture : St Bool Ty2 :=
  St.spawnFuture exTi2 false id [.value [⟨.int, .rref⟩]]

theorem exFuture_nd :
    exFuture.nd = .sigs [.stopped, .value [⟨.int, .rref⟩]] := rfl

theorem exFuture_wd :
    exFuture.wd true =
      some [.stopped, .value [⟨.int, .rref⟩], .error ⟨.exn, .val⟩] := rfl

theorem exFuture_not_sup : ¬ exFuture.Sup :=
  spawnFuture_not_sup exTi2 (e := true) rfl rfl rfl (by decide)

/-- An awaitable that yields `int&`, as a sender: `set_value_t(int&)`. -/
def exAwaitRef : List (Op Ty2) := awaitableSigs .exn (some ⟨.int, .lref⟩)

/-- **Awaited through *`sender-awaitable`* it yields `int`.** -/
theorem exRoundTrip_ref :
    awaitResult exTc exAwaitRef = some (some ⟨.int, .val⟩) := by
  decide

/-- A `void` awaitable stays `void`. -/
theorem exRoundTrip_void :
    awaitResult exTc (awaitableSigs Ty2.exn none) = some none := by
  decide

/-- `task<int&>`'s stated signatures. -/
def exTaskRefSigs : List (Op Ty2) :=
  [.value [⟨.int, .lref⟩], .error ⟨.exn, .val⟩, .stopped]

/-- **`co_await` of a `task<int&>` yields `int`.** -/
theorem exTaskRef :
    awaitResult exTc exTaskRefSigs = some (some ⟨.int, .val⟩) := by
  decide

/-- `task<int>` as a sender, awaited in a task whose start scheduler is a
`run_loop`: `await_transform` wraps it in `affine`. -/
def exInnerTask : St SE Ty2 :=
  .stated (.sigs (taskSigs (some .int) [.exn]))
    (fun _ => taskSigs (some .int) [.exn])

def exTaskInTaskSndr : St SE Ty2 :=
  St.affine exTi2 se0 id exStartRL exUnst exInnerTask

/-- The outer `co_await` has a single value type, `int`. -/
theorem exTaskInTask :
    (exTaskInTaskSndr.wd ⟨true, true⟩).map (awaitResult exTc) =
      some (some (some ⟨.int, .val⟩)) := by
  decide

end CS
end StdExec
