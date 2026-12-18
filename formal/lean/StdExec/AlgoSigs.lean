import StdExec.SchedQueries

/-!
# The completion signatures of the algorithms

Models `[exec.snd.expos]`/47 (the completion signatures of a sender made by
`make-sender`), `[exec.async.ops]` (which signature describes a completion
operation), `[exec.getcomplsigs]`/4 (signatures with and without an
environment), and the `check-types` and completion code of `just`,
`read_env`, `then`/`upon_*`, `let_*`, `continues_on` and `when_all`.

## How the draft states signatures

The draft gives no formula for the signatures of an algorithm. For a sender
made by `make-sender`, `get_completion_signatures` first evaluates the
algorithm's `check-types`. If that is a constant expression, the result is
the `completion_signatures` whose arguments "correspond to the set of
completion operations that are potentially evaluated" by starting the
operation, connected to a receiver whose environment has the type `E`, "the
first type in the list `Env..., env<>`".

So this module has three parts for each algorithm:

* `…Op`: the completion operations its code potentially evaluates, one child
  completion at a time. An operation is a tag and the types `decltype((args))`
  of its arguments, so an argument is a type with a reference kind (`Ref`).
* `…OK`: what its `check-types` tests.
* `St.…`: the sender (`St.basic` is paragraph 47).

## Baseline

The model takes the resolutions of cplusplus/sender-receiver#360 and #361:
without an environment a sender is non-dependent, dependent or ill-formed;
with one it is never dependent; and a non-dependent sender must type-check
in every environment (`St.Sup`).

## Results

* **Which signature?** (`corresponds_not_unique`) A completion operation
  whose argument is an xvalue of type `T` is described by `set_value_t(T)`
  and by `set_value_t(T&&)`: `MATCHING-SIG` equates them. Paragraph 47 does
  not say which one is the template argument, although its note says the set
  is uniquely determined. `just(42)` is `set_value_t(int)` or
  `set_value_t(int&&)`, and `value_types_of_t` differs between the two.
  Every `check-types` in this module gives the same answer for both
  (`thenOK_matching`, `letOK_matching`, `copyOK_matching`), and so does
  everything that decays (`stored_matching`). `canonSigs` is the choice that
  never names an rvalue reference, and it corresponds
  (`canonSigs_corresponds`).
* **`check-types` is exact for `then`.** It tests the function against the
  child's signatures; the code calls it with the child's completions. The two
  agree, whichever corresponding signatures are used (`thenOK_matching`).
* **Signatures without an environment are those of `env<>`.** That is one
  environment, not a bound on all of them.
  - `exThen_not_sup`: over a sender that has `set_stopped_t()` only when stop
    can be requested, `then` reports no `set_stopped_t()` without an
    environment and reports it with one.
  - `exLet_not_sup`: `let_value(just(), [] { return
    read_env(get_stop_token); })` is non-dependent as drafted, since
    `check-types` skips the returned sender when there is no environment. It
    reports `set_value_t(never_stop_token)` without an environment and
    another value type with one.
  - The fix (`St.thenFix`, `St.letFix`) computes the signatures without an
    environment from the children's signatures without one, and for `let`
    asks the returned senders too. Then the superset rule is preserved
    (`St.thenFix_sup`, `St.letFix_sup`), and the `let` example is a
    dependent sender (`exLetFix_dependent`).
* **The value part of `[exec.getcomplsigs]`/4 is not preserved.** It allows
  the two sets to differ only in error and stopped signatures. `upon_stopped`
  turns such a difference into a difference in value signatures
  (`exUpon_not_valEq`), fix or no fix.
* **`when_all` with a child that has no value completion** still contains the
  call `set_value(std::move(rcvr))`, because `values_tuple` falls back to
  `tuple<>`. So it has the signature `set_value_t()` (`exWA_value_draft`),
  and `then` after it is ill-formed unless its function takes no arguments
  (`exWA_then_draft`). With the call guarded there is no value signature and
  `then` is fine (`exWA_then_fix`).
* **`when_all` declares its storage in the wrong environment.**
  `values_tuple` uses the children's value types in `FWD-ENV-T(env)`; the
  children are connected, and checked, in `when-all-env`. A child whose value
  type depends on the stop token is stored in the wrong type
  (`exWA_store_draft`).

## Limits

* cv-qualifiers, arrays and functions are not modeled: `decay` only removes
  the reference.
* "Potentially evaluated" is taken per child completion. A call that is
  instantiated but can never run counts, as in the standard.
* `transform_sender` inside `get_completion_signatures` is not modeled; the
  senders are those of the default domain.
* One `nothrow` bit stands for all of `let`'s decay-copy, call and `connect`.
* `continues_on` and `when_all` are modeled as drafted, without the fix for
  signatures without an environment.
-/

namespace StdExec
namespace CS

/-! ### Argument types -/

/-- The reference kind of `decltype((arg))`: a prvalue, an lvalue or an
xvalue. In a signature: `T`, `T&` or `T&&`. -/
inductive Ref where
  | val
  | lref
  | rref
  deriving DecidableEq

/-- A type with its reference kind. -/
structure QT (T : Type) where
  base : T
  ref : Ref
  deriving DecidableEq

variable {T E : Type}

/-- `T` becomes `T&&`, as in `MATCHING-SIG`. -/
def Ref.norm : Ref → Ref
  | .val => .rref
  | r => r

/-- `T&&` becomes `T`. -/
def Ref.canon : Ref → Ref
  | .rref => .val
  | r => r

theorem Ref.norm_canon (r : Ref) : r.canon.norm = r.norm := by
  cases r <;> rfl

theorem Ref.canon_norm (r : Ref) : r.norm.canon = r.canon := by
  cases r <;> rfl

namespace QT

def norm (q : QT T) : QT T := ⟨q.base, q.ref.norm⟩

def canon (q : QT T) : QT T := ⟨q.base, q.ref.canon⟩

/-- `decay_t`, as far as the model goes. -/
def decay (q : QT T) : QT T := ⟨q.base, .val⟩

/-- A stored object of the decayed type, passed with `std::move`. -/
def moved (q : QT T) : QT T := ⟨q.base, .rref⟩

/-- What overload resolution sees: the type, and whether the argument is an
lvalue. `declval<T>()` and `declval<T&&>()` are the same here. -/
def cat (q : QT T) : T × Bool :=
  (q.base, match q.ref with
    | .lref => true
    | _ => false)

theorem norm_canon (q : QT T) : q.canon.norm = q.norm := by
  simp [norm, canon, Ref.norm_canon]

theorem canon_norm (q : QT T) : q.norm.canon = q.canon := by
  simp [norm, canon, Ref.canon_norm]

theorem cat_norm (q : QT T) : q.norm.cat = q.cat := by
  cases q with
  | mk b r => cases r <;> rfl

theorem moved_norm (q : QT T) : q.norm.moved = q.moved := rfl

end QT

/-! ### Completion operations and signatures -/

/-- A completion operation by its type: `set_value_t(decltype((args))...)`
and so on. A completion signature has the same shape. -/
abbrev Op (T : Type) := Completion (List (QT T)) (QT T)

namespace Op

def tag : Op T → Tag
  | .value _ => .value
  | .error _ => .error
  | .stopped => .stopped

def args : Op T → List (QT T)
  | .value ts => ts
  | .error e => [e]
  | .stopped => []

def map (g : QT T → QT T) : Op T → Op T
  | .value ts => .value (ts.map g)
  | .error e => .error (g e)
  | .stopped => .stopped

def norm (o : Op T) : Op T := o.map QT.norm

def canon (o : Op T) : Op T := o.map QT.canon

theorem tag_map (g : QT T → QT T) (o : Op T) : (o.map g).tag = o.tag := by
  cases o <;> rfl

theorem args_map (g : QT T → QT T) (o : Op T) :
    (o.map g).args = o.args.map g := by
  cases o <;> rfl

theorem map_map (g h : QT T → QT T) (o : Op T) :
    (o.map g).map h = o.map (fun q => h (g q)) := by
  cases o with
  | value ts => simp [map, List.map_map, Function.comp_def]
  | error e => rfl
  | stopped => rfl

theorem map_congr {g h : QT T → QT T} (hgh : ∀ q, g q = h q) (o : Op T) :
    o.map g = o.map h := by
  have : g = h := funext hgh
  rw [this]

theorem norm_canon (o : Op T) : o.canon.norm = o.norm := by
  unfold norm canon
  rw [map_map]
  exact map_congr QT.norm_canon o

theorem canon_norm (o : Op T) : o.norm.canon = o.canon := by
  unfold norm canon
  rw [map_map]
  exact map_congr QT.canon_norm o

end Op

/-- `MATCHING-SIG`: the same after `T` is read as `T&&`. -/
def Matching (a b : Op T) : Prop := a.norm = b.norm

instance [DecidableEq T] (a b : Op T) : Decidable (Matching a b) :=
  inferInstanceAs (Decidable (a.norm = b.norm))

namespace Matching

theorem refl (a : Op T) : Matching a a := rfl

theorem symm {a b : Op T} (h : Matching a b) : Matching b a := Eq.symm h

theorem trans {a b c : Op T} (h₁ : Matching a b) (h₂ : Matching b c) :
    Matching a c :=
  Eq.trans h₁ h₂

theorem tag {a b : Op T} (h : Matching a b) : a.tag = b.tag := by
  have key : ∀ o : Op T, o.norm.tag = o.tag := fun o => Op.tag_map _ o
  rw [← key a, h, key b]

/-- Matching operations look the same to overload resolution. -/
theorem cats {a b : Op T} (h : Matching a b) :
    a.args.map QT.cat = b.args.map QT.cat := by
  have key : ∀ o : Op T, o.norm.args.map QT.cat = o.args.map QT.cat := by
    intro o
    unfold Op.norm
    rw [Op.args_map, List.map_map]
    congr 1
    exact funext QT.cat_norm
  rw [← key a, h, key b]

theorem canon {a b : Op T} (h : Matching a b) : a.canon = b.canon := by
  rw [← Op.canon_norm a, h, Op.canon_norm]

theorem canon_self (a : Op T) : Matching a.canon a := Op.norm_canon a

end Matching

/-- Every operation of `a` is described by something in `b`. -/
def Sub (a b : List (Op T)) : Prop :=
  ∀ o, o ∈ a → ∃ o', o' ∈ b ∧ Matching o o'

instance [DecidableEq T] (a b : List (Op T)) : Decidable (Sub a b) := by
  unfold Sub
  exact inferInstance

theorem Sub.refl (a : List (Op T)) : Sub a a :=
  fun o ho => ⟨o, ho, Matching.refl o⟩

theorem Sub.trans {a b c : List (Op T)} (h₁ : Sub a b) (h₂ : Sub b c) :
    Sub a c := by
  intro o ho
  obtain ⟨o', ho', hm⟩ := h₁ o ho
  obtain ⟨o'', ho'', hm'⟩ := h₂ o' ho'
  exact ⟨o'', ho'', hm.trans hm'⟩

theorem Sub.append {a b c d : List (Op T)} (h₁ : Sub a b) (h₂ : Sub c d) :
    Sub (a ++ c) (b ++ d) := by
  intro o ho
  rcases List.mem_append.1 ho with ho | ho
  · obtain ⟨o', ho', hm⟩ := h₁ o ho
    exact ⟨o', List.mem_append.2 (Or.inl ho'), hm⟩
  · obtain ⟨o', ho', hm⟩ := h₂ o ho
    exact ⟨o', List.mem_append.2 (Or.inr ho'), hm⟩

theorem flatMap_sub {a b : List (Op T)} {g g' : Op T → List (Op T)}
    (h : Sub a b)
    (hg : ∀ o, o ∈ a → ∀ o', o' ∈ b → Matching o o' → Sub (g o) (g' o')) :
    Sub (a.flatMap g) (b.flatMap g') := by
  intro x hx
  obtain ⟨o, ho, hxo⟩ := List.mem_flatMap.1 hx
  obtain ⟨o', ho', hm⟩ := h o ho
  obtain ⟨x', hx', hmx⟩ := hg o ho o' ho' hm x hxo
  exact ⟨x', List.mem_flatMap.2 ⟨o', ho', hx'⟩, hmx⟩

theorem all_of_sub {a b : List (Op T)} {p p' : Op T → Bool} (h : Sub a b)
    (hp : ∀ o o', Matching o o' → p' o' = true → p o = true)
    (hb : b.all p' = true) : a.all p = true := by
  rw [List.all_eq_true] at hb ⊢
  intro o ho
  obtain ⟨o', ho', hm⟩ := h o ho
  exact hp o o' hm (hb o' ho')

/-! ### Which signatures correspond to a set of operations

`[exec.snd.expos]`/47 with `[exec.async.ops]`: the template arguments are
signatures associated with the operations, one for each. -/

/-- `cs` is a set of signatures for the operations `ops`. -/
def Corresponds (cs ops : List (Op T)) : Prop :=
  Sub ops cs ∧ Sub cs ops ∧
    ∀ s, s ∈ cs → ∀ s', s' ∈ cs → Matching s s' → s = s'

/-- Two answers for the same operations describe each other. -/
theorem Corresponds.sub {cs cs' ops : List (Op T)} (h : Corresponds cs ops)
    (h' : Corresponds cs' ops) : Sub cs cs' :=
  h.2.1.trans h'.1

/-- The signatures that name no rvalue reference. -/
def canonSigs [DecidableEq T] (ops : List (Op T)) : List (Op T) :=
  dedup (ops.map Op.canon)

theorem canonSigs_corresponds [DecidableEq T] (ops : List (Op T)) :
    Corresponds (canonSigs ops) ops := by
  refine ⟨?_, ?_, ?_⟩
  · intro o ho
    exact ⟨o.canon, mem_dedup.2 (List.mem_map.2 ⟨o, ho, rfl⟩),
      (Matching.canon_self o).symm⟩
  · intro s hs
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 (mem_dedup.1 hs)
    exact ⟨o, ho, Matching.canon_self o⟩
  · intro s hs s' hs' hm
    obtain ⟨o, _, rfl⟩ := List.mem_map.1 (mem_dedup.1 hs)
    obtain ⟨o', _, rfl⟩ := List.mem_map.1 (mem_dedup.1 hs')
    have h : Matching o o' :=
      ((Matching.canon_self o).symm.trans hm).trans (Matching.canon_self o')
    exact h.canon

/-- **The signatures are not determined.** For the one operation of
`just(t)`, whose argument is an xvalue, `set_value_t(T)` and
`set_value_t(T&&)` both correspond, and they are different signatures. -/
theorem corresponds_not_unique (t : T) :
    ∃ ops cs cs' : List (Op T),
      Corresponds cs ops ∧ Corresponds cs' ops ∧ cs ≠ cs' := by
  refine ⟨[.value [⟨t, .rref⟩]], [.value [⟨t, .val⟩]],
    [.value [⟨t, .rref⟩]], ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ?_⟩
  · intro o ho
    rw [List.mem_singleton] at ho
    subst ho
    exact ⟨_, List.mem_singleton.2 rfl, rfl⟩
  · intro o ho
    rw [List.mem_singleton] at ho
    subst ho
    exact ⟨_, List.mem_singleton.2 rfl, rfl⟩
  · intro s hs s' hs' _
    rw [List.mem_singleton] at hs hs'
    rw [hs, hs']
  · exact Sub.refl _
  · exact Sub.refl _
  · intro s hs s' hs' _
    rw [List.mem_singleton] at hs hs'
    rw [hs, hs']
  · intro h
    simp at h

/-! ### Senders -/

/-- The answer of `get_completion_signatures` without an environment. The
operations stand for any signatures that correspond to them. -/
inductive Ans (T : Type) where
  | sigs (ops : List (Op T))
  | dependent
  | ill

/-- The outcome of `check-types`: a constant expression, an exception that
`dependent_sender_error` matches (or, without an environment, an ill-formed
call), or any other failure. -/
inductive Check where
  | ok
  | dependent
  | fails
  deriving DecidableEq

def Check.ofBool : Bool → Check
  | true => .ok
  | false => .fails

/-- Both checks, the first one first. -/
def Check.and : Check → Check → Check
  | .ok, c => c
  | .fails, _ => .fails
  | .dependent, .fails => .fails
  | .dependent, _ => .dependent

def checkAll (l : List Check) : Check := l.foldr Check.and .ok

theorem Check.and_ok {a b : Check} : a.and b = .ok ↔ a = .ok ∧ b = .ok := by
  cases a <;> cases b <;> simp [Check.and]

theorem checkAll_ok {l : List Check} :
    checkAll l = .ok ↔ ∀ c, c ∈ l → c = .ok := by
  induction l with
  | nil => simp [checkAll]
  | cons a l ih =>
    have : checkAll (a :: l) = a.and (checkAll l) := rfl
    rw [this, Check.and_ok, ih]
    simp

/-- A sender, statically: its answer without an environment, and the
operations it potentially evaluates when connected in an environment
(`none`: it does not type-check there). -/
structure St (E T : Type) where
  nd : Ans T
  wd : E → Option (List (Op T))

namespace St

/-- `get_completion_signatures<Sndr, Env...>()`. -/
def ask (s : St E T) : Option E → Ans T
  | none => s.nd
  | some e =>
    match s.wd e with
    | some ops => .sigs ops
    | none => .ill

/-- The signatures without an environment, if there are any. -/
def ndOps (s : St E T) : List (Op T) :=
  match s.nd with
  | .sigs ops => ops
  | _ => []

/-- `[exec.getcomplsigs]`/4 with #360, the superset part: a non-dependent
sender type-checks in every environment, and what it does there is described
by its signatures without one. -/
def Sup (s : St E T) : Prop :=
  ∀ ops0, s.nd = .sigs ops0 →
    ∀ e, ∃ opsE, s.wd e = some opsE ∧ Sub opsE ops0

/-- `[exec.getcomplsigs]`/4, the rest: the difference is in error and stopped
signatures only, so every value signature without an environment is there
with one. -/
def ValEq (s : St E T) : Prop :=
  ∀ ops0, s.nd = .sigs ops0 → ∀ e opsE, s.wd e = some opsE →
    ∀ o, o ∈ ops0 → o.tag = .value → ∃ o', o' ∈ opsE ∧ Matching o o'

/-- **`[exec.snd.expos]`/47-49.** A sender made by `make-sender`: `check` is
its `check-types`, `ops e` what it potentially evaluates with a receiver
whose environment is `e`. Without an environment the receiver's environment
is `env<>`, here `env0`. -/
def basic (env0 : E) (check : Option E → Check) (ops : E → List (Op T)) :
    St E T where
  nd :=
    match check none with
    | .ok => .sigs (ops env0)
    | .dependent => .dependent
    | .fails => .ill
  wd e :=
    match check (some e) with
    | .ok => some (ops e)
    | _ => none

/-- The fix: without an environment the signatures are `ops0`, computed from
the children's signatures without one. -/
def basicFix (check : Option E → Check) (ops0 : List (Op T))
    (ops : E → List (Op T)) : St E T where
  nd :=
    match check none with
    | .ok => .sigs ops0
    | .dependent => .dependent
    | .fails => .ill
  wd e :=
    match check (some e) with
    | .ok => some (ops e)
    | _ => none

theorem basicFix_nd {check : Option E → Check} {ops0 o : List (Op T)}
    {ops : E → List (Op T)} (h : (basicFix check ops0 ops).nd = .sigs o) :
    check none = .ok ∧ o = ops0 := by
  unfold basicFix at h
  simp only at h
  cases hc : check none <;> rw [hc] at h <;> simp at h
  exact ⟨rfl, h.symm⟩

theorem basicFix_wd {check : Option E → Check} {ops0 : List (Op T)}
    {ops : E → List (Op T)} {e : E} (h : check (some e) = .ok) :
    (basicFix check ops0 ops).wd e = some (ops e) := by
  unfold basicFix
  simp only
  rw [h]

end St

/-- An adaptor's use of a child's answer: an exception propagates, and
signatures are tested with `p`. -/
def chk (a : Ans T) (p : List (Op T) → Check) : Check :=
  match a with
  | .sigs ops => p ops
  | .dependent => .dependent
  | .ill => .fails

theorem chk_ok {a : Ans T} {p : List (Op T) → Check} (h : chk a p = .ok) :
    ∃ ops, a = .sigs ops ∧ p ops = .ok := by
  cases a with
  | sigs ops => exact ⟨ops, rfl, h⟩
  | dependent => simp [chk] at h
  | ill => simp [chk] at h

theorem Check.ofBool_ok {b : Bool} : Check.ofBool b = .ok ↔ b = true := by
  cases b <;> simp [Check.ofBool]

/-! ### Factories -/

section Factories

variable (env0 : E)

/-- `just(ts...)`: `set_value(std::move(rcvr), std::move(ts)...)`. -/
def St.just (ts : List T) : St E T :=
  .basic env0 (fun _ => .ok) (fun _ => [.value (ts.map (⟨·, .rref⟩))])

/-- `just_error(t)`. -/
def St.justError (t : T) : St E T :=
  .basic env0 (fun _ => .ok) (fun _ => [.error ⟨t, .rref⟩])

/-- The operation `set_error(std::move(rcvr), current_exception())`. -/
def exnOp (exn : T) : Op T := .error ⟨exn, .val⟩

/-- `read_env(q)`. `q e` is the type of `q(env)` and whether the call is
`noexcept`; `none` if it is ill-formed or `void`. Its `check-types` takes
exactly one environment, so without one the sender is dependent. -/
def St.readEnv (exn : T) (q : E → Option (QT T × Bool)) : St E T :=
  .basic env0
    (fun
      | none => .dependent
      | some e => .ofBool (q e).isSome)
    (fun e =>
      match q e with
      | some (t, nt) => .value [t] :: (if nt then [] else [exnOp exn])
      | none => [])

end Factories

/-! ### `then`, `upon_error`, `upon_stopped` -/

/-- A function object: for the types and value categories of the arguments,
`none` if the call is ill-formed, otherwise the type of the result (`none`
for `void`) and whether the call is `noexcept`. -/
structure Fn (T : Type) where
  call : List (T × Bool) → Option (Option (QT T) × Bool)

section Then

variable (exn : T) (tag : Tag) (f : Fn T)

/-- `impls-for<then-cpo>::complete` on one child completion. For the
adaptor's own tag: `TRY-SET-VALUE(rcvr, invoke(fn, args...))`. Otherwise the
completion is forwarded. -/
def thenOp (o : Op T) : List (Op T) :=
  if o.tag = tag then
    match f.call (o.args.map QT.cat) with
    | some (r, nt) => .value r.toList :: (if nt then [] else [exnOp exn])
    | none => []
  else [o]

/-- `check-types` for one signature: `invocable<Fn, Ts...>`. -/
def thenOK (o : Op T) : Bool :=
  !decide (o.tag = tag) || (f.call (o.args.map QT.cat)).isSome

/-- **The test does not depend on which signatures correspond**, and it is
the same on the child's signatures as on the child's completions. -/
theorem thenOK_matching {o o' : Op T} (hm : Matching o o') :
    thenOK tag f o = thenOK tag f o' := by
  unfold thenOK
  rw [hm.tag, hm.cats]

theorem thenOp_sub {o o' : Op T} (hm : Matching o o') :
    Sub (thenOp exn tag f o) (thenOp exn tag f o') := by
  unfold thenOp
  rw [hm.tag, hm.cats]
  by_cases ht : o'.tag = tag
  · simp only [ht, ↓reduceIte]
    exact Sub.refl _
  · simp only [ht, ↓reduceIte]
    intro x hx
    rw [List.mem_singleton] at hx
    exact ⟨o', List.mem_singleton.2 rfl, hx ▸ hm⟩

variable (env0 : E) (fwd : E → E)

/-- The `check-types` of `then`. -/
def thenCheck (c : St E T) (e? : Option E) : Check :=
  chk (c.ask (e?.map fwd)) (fun ops => .ofBool (ops.all (thenOK tag f)))

/-- `then(c, f)` (or `upon_error`, `upon_stopped`) as drafted. -/
def St.then (c : St E T) : St E T :=
  .basic env0 (thenCheck tag f fwd c)
    (fun e => ((c.wd (fwd e)).getD []).flatMap (thenOp exn tag f))

/-- With the fix: without an environment, the child's signatures without
one are transformed. -/
def St.thenFix (c : St E T) : St E T :=
  .basicFix (thenCheck tag f fwd c) (c.ndOps.flatMap (thenOp exn tag f))
    (fun e => ((c.wd (fwd e)).getD []).flatMap (thenOp exn tag f))

/-- **With the fix, the superset rule is preserved.** -/
theorem St.thenFix_sup {c : St E T} (hc : c.Sup) :
    (St.thenFix exn tag f fwd c).Sup := by
  intro ops0 h0 e
  obtain ⟨hck, rfl⟩ := St.basicFix_nd h0
  obtain ⟨co, hco, hp⟩ := chk_ok hck
  have hnd : c.nd = .sigs co := hco
  obtain ⟨ce, hce, hsub⟩ := hc co hnd (fwd e)
  have hpe : ce.all (thenOK tag f) = true :=
    all_of_sub hsub (fun o o' hm h => (thenOK_matching tag f hm).trans h)
      (Check.ofBool_ok.1 hp)
  have hcke : thenCheck tag f fwd c (some e) = .ok := by
    unfold thenCheck
    simp only [Option.map, St.ask, hce, chk]
    exact Check.ofBool_ok.2 hpe
  refine ⟨_, St.basicFix_wd hcke, ?_⟩
  simp only [hce, Option.getD, St.ndOps, hnd]
  exact flatMap_sub hsub (fun o _ o' _ hm => thenOp_sub exn tag f hm)

end Then

/-! ### `let_value`, `let_error`, `let_stopped` -/

/-- What calling the function gives. -/
inductive LetRes (E T : Type) where
  | notInvocable
  | notSender
  /-- A sender; `nothrow` says that the call and the `connect` of the result
  are `noexcept`. -/
  | sender (s : St E T) (nothrow : Bool)

/-- A function object for `let`: it is called with lvalues of the decayed
types, so only the types matter. -/
structure LetFn (E T : Type) where
  call : List T → LetRes E T

/-- What the model needs to know about types. -/
structure TyInfo (T : Type) where
  /-- `exception_ptr`. -/
  exn : T
  /-- `constructible_from<decay_t<T>, T>`. -/
  copyable : T × Bool → Bool
  /-- `is_nothrow_constructible_v<decay_t<T>, T>`. -/
  nothrowCopy : T × Bool → Bool

section Let

variable (ti : TyInfo T) (tag : Tag) (f : LetFn E T)

/-- The arguments `f` is called with for a completion. -/
def letArgs (o : Op T) : List T := (o.args.map QT.cat).map Prod.fst

/-- `is-valid-let-sender` for one signature. `je?` is the environment of the
returned sender; with `none`, that sender is not looked at. -/
def letOK (je? : Option E) (o : Op T) : Bool :=
  !decide (o.tag = tag) ||
    ((o.args.map QT.cat).all ti.copyable &&
      match f.call (letArgs o) with
      | .sender s _ =>
        (match je? with
        | none => true
        | some je => (s.wd je).isSome)
      | _ => false)

/-- `let-state::impl` on one child completion, with the returned sender
connected in `je`. -/
def letOp (je : E) (o : Op T) : List (Op T) :=
  if o.tag = tag then
    match f.call (letArgs o) with
    | .sender s nt =>
      (s.wd je).getD [] ++
        (if nt && (o.args.map QT.cat).all ti.nothrowCopy then []
          else [exnOp ti.exn])
    | _ => []
  else [o]

theorem letOK_matching {je? : Option E} {o o' : Op T} (hm : Matching o o') :
    letOK ti tag f je? o = letOK ti tag f je? o' := by
  unfold letOK letArgs
  rw [hm.tag, hm.cats]

variable (env0 : E) (fwd j : E → E)

/-- `let_value(c, f)` (or `let_error`, `let_stopped`) as drafted. `j e` is
the environment of the returned senders, `JOIN-ENV(let-env, FWD-ENV(e))`. -/
def St.let_ (c : St E T) : St E T :=
  .basic env0
    (fun e? => chk (c.ask (e?.map fwd))
      (fun ops => .ofBool (ops.all (letOK ti tag f (e?.map j)))))
    (fun e => ((c.wd (fwd e)).getD []).flatMap (letOp ti tag f (j e)))

/-- The fix, for one signature without an environment: the returned sender is
asked without one, and the answer is passed on. -/
def letNd (o : Op T) : Check :=
  if o.tag = tag then
    if (o.args.map QT.cat).all ti.copyable then
      match f.call (letArgs o) with
      | .sender s _ =>
        (match s.nd with
        | .sigs _ => .ok
        | .dependent => .dependent
        | .ill => .fails)
      | _ => .fails
    else .fails
  else .ok

/-- The fix: the operations without an environment. -/
def letOpNd (o : Op T) : List (Op T) :=
  if o.tag = tag then
    match f.call (letArgs o) with
    | .sender s nt =>
      s.ndOps ++
        (if nt && (o.args.map QT.cat).all ti.nothrowCopy then []
          else [exnOp ti.exn])
    | _ => []
  else [o]

/-- The `check-types` of `let` with the fix. -/
def letCheckFix (c : St E T) : Option E → Check
  | none => chk c.nd (fun ops => checkAll (ops.map (letNd ti tag f)))
  | some e => chk (c.ask (some (fwd e)))
      (fun ops => .ofBool (ops.all (letOK ti tag f (some (j e)))))

/-- `let` with the fix. -/
def St.letFix (c : St E T) : St E T :=
  .basicFix (letCheckFix ti tag f fwd j c)
    (c.ndOps.flatMap (letOpNd ti tag f))
    (fun e => ((c.wd (fwd e)).getD []).flatMap (letOp ti tag f (j e)))

theorem letNd_ok {o : Op T} (h : letNd ti tag f o = .ok) (ht : o.tag = tag) :
    ∃ s nt so, (o.args.map QT.cat).all ti.copyable = true ∧
      f.call (letArgs o) = .sender s nt ∧ s.nd = .sigs so := by
  unfold letNd at h
  simp only [ht, ↓reduceIte] at h
  by_cases hc : (o.args.map QT.cat).all ti.copyable = true
  · simp only [hc, ↓reduceIte] at h
    cases hcall : f.call (letArgs o) with
    | notInvocable => simp [hcall] at h
    | notSender => simp [hcall] at h
    | sender s nt =>
      simp only [hcall] at h
      cases hnd : s.nd with
      | sigs so => exact ⟨s, nt, so, hc, rfl, hnd⟩
      | dependent => simp [hnd] at h
      | ill => simp [hnd] at h
  · simp [hc] at h

/-- **With the fix, the superset rule is preserved**, if the senders that the
function returns obey it. -/
theorem St.letFix_sup {c : St E T} (hc : c.Sup)
    (hf : ∀ args s nt, f.call args = .sender s nt → s.Sup) :
    (St.letFix ti tag f fwd j c).Sup := by
  intro ops0 h0 e
  obtain ⟨hck, rfl⟩ := St.basicFix_nd h0
  obtain ⟨co, hco, hp⟩ := chk_ok hck
  have hnd : c.nd = .sigs co := hco
  have hall : ∀ o, o ∈ co → letNd ti tag f o = .ok := by
    intro o ho
    exact checkAll_ok.1 hp _ (List.mem_map.2 ⟨o, ho, rfl⟩)
  obtain ⟨ce, hce, hsub⟩ := hc co hnd (fwd e)
  have hpe : ce.all (letOK ti tag f (some (j e))) = true := by
    rw [List.all_eq_true]
    intro o ho
    obtain ⟨o', ho', hm⟩ := hsub o ho
    rw [letOK_matching ti tag f hm]
    unfold letOK
    by_cases ht : o'.tag = tag
    · obtain ⟨s, nt, so, hcp, hcall, hsnd⟩ := letNd_ok ti tag f (hall o' ho') ht
      obtain ⟨se, hse, _⟩ := hf _ s nt hcall so hsnd (j e)
      simp [ht, hcp, hcall, hse]
    · simp [ht]
  have hcke : letCheckFix ti tag f fwd j c (some e) = .ok := by
    unfold letCheckFix
    simp only [St.ask, hce, chk]
    exact Check.ofBool_ok.2 hpe
  refine ⟨_, St.basicFix_wd hcke, ?_⟩
  simp only [hce, Option.getD, St.ndOps, hnd]
  apply flatMap_sub hsub
  intro o _ o' ho' hm
  unfold letOp letOpNd letArgs
  rw [hm.tag, hm.cats]
  by_cases ht : o'.tag = tag
  · obtain ⟨s, nt, so, _, hcall, hsnd⟩ := letNd_ok ti tag f (hall o' ho') ht
    obtain ⟨se, hse, hss⟩ := hf _ s nt hcall so hsnd (j e)
    have hcall' : f.call ((o'.args.map QT.cat).map Prod.fst) = .sender s nt :=
      hcall
    simp only [ht, ↓reduceIte, hcall', hse, Option.getD, St.ndOps, hsnd]
    exact Sub.append hss (Sub.refl _)
  · simp only [ht, ↓reduceIte]
    intro x hx
    rw [List.mem_singleton] at hx
    exact ⟨o', List.mem_singleton.2 rfl, hx ▸ hm⟩

end Let

/-! ### `continues_on` -/

section ContinuesOn

variable (ti : TyInfo T)

/-- A result datum is stored decayed and sent on with `std::move`. -/
def stored (o : Op T) : Op T := o.map QT.moved

/-- What is stored does not depend on which signatures correspond. -/
theorem stored_matching {o o' : Op T} (hm : Matching o o') :
    stored o = stored o' := by
  have key : ∀ x : Op T, stored x.norm = stored x := by
    intro x
    unfold stored Op.norm
    rw [Op.map_map]
    exact Op.map_congr QT.moved_norm x
  rw [← key o, hm, key o']

/-- `decay-copyable-result-datums` for one signature. -/
def copyOK (o : Op T) : Bool := (o.args.map QT.cat).all ti.copyable

theorem copyOK_matching {o o' : Op T} (hm : Matching o o') :
    copyOK ti o = copyOK ti o' := by
  unfold copyOK
  rw [hm.cats]

/-- Whether decay-copying the datums of a completion is `noexcept`. -/
def nothrowOp (o : Op T) : Bool := (o.args.map QT.cat).all ti.nothrowCopy

/-- What `continues_on` potentially evaluates: every child completion from
storage; `exception_ptr` if some copy can throw; and the error and stopped
completions of the schedule-sender. -/
def contOps (sch ops : List (Op T)) : List (Op T) :=
  ops.map stored ++
    (if ops.all (nothrowOp ti) then [] else [.error ⟨ti.exn, .rref⟩]) ++
    sch.filter (fun o => !decide (o.tag = .value))

variable (env0 : E) (fwd : E → E)

/-- `continues_on(c, sch)` as drafted; `sch` is the schedule-sender. -/
def St.continuesOn (sch c : St E T) : St E T :=
  .basic env0
    (fun e? => (chk (sch.ask (e?.map fwd)) (fun _ => .ok)).and
      (chk (c.ask (e?.map fwd)) (fun ops => .ofBool (ops.all (copyOK ti)))))
    (fun e => contOps ti ((sch.wd (fwd e)).getD []) ((c.wd (fwd e)).getD []))

end ContinuesOn

/-! ### `when_all` -/

section WhenAll

variable [DecidableEq T] (ti : TyInfo T)

def valueOps (ops : List (Op T)) : List (Op T) :=
  ops.filter (fun o => decide (o.tag = .value))

/-- `cs.count-of(set_value)`: the number of value signatures. -/
def valueCount (ops : List (Op T)) : Nat :=
  (dedup ((valueOps ops).map Op.norm)).length

/-- The `check-types` of `when_all` for one child. -/
def waChildOK (ops : List (Op T)) : Bool :=
  decide (valueCount ops ≤ 1) && ops.all (copyOK ti)

/-- The stored values of a child: its one value completion, decayed. -/
def waValues (ops : List (Op T)) : List (QT T) :=
  match valueOps ops with
  | o :: _ => o.args.map QT.moved
  | [] => []

/-- The value completion as drafted. If a child has no value signature,
`values_tuple` is `tuple<>` and the call is `set_value(std::move(rcvr))`. -/
def waValueDraft (cs : List (List (Op T))) : List (Op T) :=
  if cs.all (fun ops => valueCount ops == 1) then
    [.value (cs.flatMap waValues)]
  else [.value []]

/-- With the call guarded: no value completion unless every child has one. -/
def waValueFix (cs : List (List (Op T))) : List (Op T) :=
  if cs.all (fun ops => valueCount ops == 1) then
    [.value (cs.flatMap waValues)]
  else []

def errorOps (ops : List (Op T)) : List (Op T) :=
  ops.filter (fun o => decide (o.tag = .error))

/-- What `when_all` potentially evaluates, given the rule for the value
completion. -/
def waOps (valueRule : List (List (Op T)) → List (Op T))
    (cs : List (List (Op T))) : List (Op T) :=
  valueRule cs ++
    cs.flatMap (fun ops => (errorOps ops).map stored) ++
    (if cs.all (fun ops => ops.all (nothrowOp ti)) then []
      else [.error ⟨ti.exn, .rref⟩]) ++
    (if cs.any (fun ops => ops.any (fun o => decide (o.tag = .stopped)))
      then [.stopped] else [])

variable (env0 : E) (wa : E → E)

/-- `when_all(cs...)`. `wa e` is `when-all-env` over `e`, the environment the
children are checked and connected in. -/
def St.whenAll (valueRule : List (List (Op T)) → List (Op T))
    (cs : List (St E T)) : St E T :=
  .basic env0
    (fun e? => checkAll (cs.map fun c =>
      chk (c.ask (e?.map wa)) (fun ops => .ofBool (waChildOK ti ops))))
    (fun e => waOps ti valueRule (cs.map fun c => (c.wd (wa e)).getD []))

/-- A child's value completions fit the storage declared for it: every value
it sends has the decayed types of a declared one. -/
def StoreOK (declared actual : List (Op T)) : Prop :=
  ∀ o, o ∈ valueOps actual →
    ∃ o', o' ∈ valueOps declared ∧
      o.args.map QT.decay = o'.args.map QT.decay

instance (declared actual : List (Op T)) :
    Decidable (StoreOK declared actual) := by
  unfold StoreOK
  exact inferInstance

omit [DecidableEq T] in
/-- Declared in the environment the child is connected in, the storage
fits. -/
theorem storeOK_self (ops : List (Op T)) : StoreOK ops ops :=
  fun o ho => ⟨o, ho, rfl⟩

end WhenAll

/-! ### Examples -/

/-- The types of the examples. -/
inductive Ty where
  | int
  | never
  | inplace
  | exn
  deriving DecidableEq

/-- Everything can be copied without throwing. -/
def exTi : TyInfo Ty := ⟨.exn, fun _ => true, fun _ => true⟩

/-- The environments of the examples are `Bool`: whether stop can be
requested. `env<>` is `false`; its stop token is `never_stop_token`. -/
def exFwd : Bool → Bool := id

/-- A user's sender that completes with `set_stopped` only when stop can be
requested, and says so: without an environment it lists both. It obeys
`[exec.getcomplsigs]`/4. -/
def exUser : St Bool Ty where
  nd := .sigs [.value [], .stopped]
  wd e := some (if e then [.value [], .stopped] else [.value []])

theorem exUser_sup : exUser.Sup := by
  intro ops0 h e
  have : ops0 = [.value [], .stopped] := by
    injection h with h
    exact h.symm
  subst this
  cases e
  · exact ⟨_, rfl, by decide⟩
  · exact ⟨_, rfl, by decide⟩

theorem exUser_valEq : exUser.ValEq := by
  intro ops0 h e opsE he o ho ht
  have : ops0 = [.value [], .stopped] := by
    injection h with h
    exact h.symm
  subst this
  have ho' : o = .value [] := by
    simp at ho
    rcases ho with rfl | rfl
    · rfl
    · simp [Op.tag] at ht
  subst ho'
  cases e
  · injection he with he
    subst he
    exact ⟨_, by simp, rfl⟩
  · injection he with he
    subst he
    exact ⟨_, by simp, rfl⟩

/-- `[] noexcept { return 0; }`. -/
def exF0 : Fn Ty where
  call
    | [] => some (some ⟨.int, .val⟩, true)
    | _ => none

/-- `then(exUser, exF0)` as drafted. -/
def exThen : St Bool Ty := St.then .exn .value exF0 false exFwd exUser

/-- **As drafted, `then` breaks the superset rule.** Without an environment
its signatures are those of `env<>`: no `set_stopped_t()`. With a stop token
it has one. -/
theorem exThen_not_sup : ¬exThen.Sup := by
  intro h
  obtain ⟨opsE, he, hs⟩ := h [.value [⟨.int, .val⟩]] rfl true
  have : opsE = [.value [⟨.int, .val⟩], .stopped] := by
    injection he with he
    exact he.symm
  subst this
  revert hs
  decide

/-- With the fix it has both, and obeys the rule. -/
theorem exThenFix_sup :
    (St.thenFix .exn .value exF0 exFwd exUser).Sup :=
  St.thenFix_sup Ty.exn .value exF0 exFwd exUser_sup

/-- `upon_stopped(exUser, exF0)`, with the fix. -/
def exUpon : St Bool Ty := St.thenFix .exn .stopped exF0 exFwd exUser

/-- **The value part of the rule is not preserved.** `upon_stopped` turns the
child's extra `set_stopped_t()` into an extra `set_value_t(int)`. -/
theorem exUpon_not_valEq : exUpon.Sup ∧ ¬exUpon.ValEq := by
  refine ⟨St.thenFix_sup Ty.exn .stopped exF0 exFwd exUser_sup, ?_⟩
  intro h
  obtain ⟨o', ho', hm⟩ :=
    h [.value [], .value [⟨.int, .val⟩]] rfl false [.value []] rfl
      (.value [⟨.int, .val⟩]) (by simp) rfl
  rw [List.mem_singleton] at ho'
  subst ho'
  revert hm
  decide

/-- `get_stop_token`: `never_stop_token` in `env<>`, `inplace_stop_token`
where stop can be requested. -/
def exStopToken : St Bool Ty :=
  St.readEnv false .exn
    (fun e => some (⟨if e then .inplace else .never, .val⟩, true))

/-- `[] noexcept { return read_env(get_stop_token); }`. -/
def exLetF : LetFn Bool Ty where
  call
    | [] => .sender exStopToken true
    | _ => .notInvocable

/-- `let_value(just(), exLetF)` as drafted. -/
def exLet : St Bool Ty :=
  St.let_ exTi .value exLetF false exFwd id (St.just false [])

/-- As drafted it is non-dependent, with the value type of `env<>`. -/
theorem exLet_nd : exLet.nd = .sigs [.value [⟨.never, .val⟩]] := rfl

/-- With a stop token its value type is another one. -/
theorem exLet_wd :
    exLet.wd true = some [.value [⟨.inplace, .val⟩]] := rfl

/-- **As drafted, `let` over a function that returns a dependent sender
breaks the superset rule.** -/
theorem exLet_not_sup : ¬exLet.Sup := by
  intro h
  obtain ⟨opsE, he, hs⟩ := h _ exLet_nd true
  have : opsE = [.value [⟨.inplace, .val⟩]] := by
    rw [exLet_wd] at he
    injection he with he
    exact he.symm
  subst this
  revert hs
  decide

/-- With the fix it is a dependent sender. -/
theorem exLetFix_dependent :
    (St.letFix exTi .value exLetF exFwd id (St.just false [])).nd
      = .dependent := rfl

/-- `when_all(just(0), just_error(0))`, by the rule for the value
completion. -/
def exWA (valueRule : List (List (Op Ty)) → List (Op Ty)) : St Bool Ty :=
  St.whenAll exTi false id valueRule
    [St.just false [.int], St.justError false .int]

/-- **As drafted, `when_all` with a child that has no value completion has
the signature `set_value_t()`.** -/
theorem exWA_value_draft :
    (exWA waValueDraft).wd false =
      some [.value [], .error ⟨.int, .rref⟩] := by
  decide

/-- With the call guarded it has no value signature. -/
theorem exWA_value_fix :
    (exWA waValueFix).wd false = some [.error ⟨.int, .rref⟩] := by
  decide

/-- `[](int) noexcept {}`. -/
def exFInt : Fn Ty where
  call
    | [(.int, _)] => some (none, true)
    | _ => none

/-- **So `then` after it is ill-formed as drafted**, although its function
is never called. -/
theorem exWA_then_draft :
    (St.then .exn .value exFInt false exFwd (exWA waValueDraft)).wd false
      = none := by
  decide

theorem exWA_then_fix :
    (St.then .exn .value exFInt false exFwd (exWA waValueFix)).wd false
      = some [.error ⟨.int, .rref⟩] := by
  decide

/-- **`values_tuple` is declared in the wrong environment.** For
`when_all(read_env(get_stop_token))` and a receiver whose token is
`never_stop_token`, the storage is declared for `never_stop_token` (the
child's value type in `FWD-ENV-T(env)`) and the child, connected in
`when-all-env`, sends an `inplace_stop_token`. -/
theorem exWA_store_draft :
    ¬StoreOK ((exStopToken.wd (exFwd false)).getD [])
      ((exStopToken.wd true).getD []) := by
  decide

end CS
end StdExec
