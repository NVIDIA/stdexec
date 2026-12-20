import StdExec.Signatures
import StdExec.Env

/-!
# Senders and `get_completion_signatures`
(models `[exec.getcomplsigs]`, `[exec.snd.concepts]`)

`get_completion_signatures<Sndr, Env...>()` is a `consteval` function that
either returns a set of completion signatures or throws. Throwing makes the
call not a constant expression, which is how `sender_in` fails; throwing
`dependent_sender_error` specifically is how a sender says "ask me again with
an environment". So asking a sender for its signatures has three outcomes
(`Outcome`): a signature set, *dependent*, or an error.

*Dependent* is an answer only to the question asked without an environment.
With an environment there is nothing left to wait for: if the signatures
cannot be computed, the sender fails to type-check, whatever was thrown. So
`getSigs` with an environment yields a signature set or an error, never
*dependent* (`getSigs_env_ne_dependent`).

Signatures are pure type information. Everything here is at the level of
types: `S` is the sender types and `E` the environment *types*. An
environment's value plays no part.

What a sender type provides is abstracted as a `SenderSpec`:

* `member s env?` — the sender's own `get_completion_signatures` member,
  called with or without an environment; `none` when that call is ill-formed;
* `awaitResult s env?` — whether the type is awaitable (in the promise type
  for that environment), and its await-result type (`none` for `void`);
* `transform s env` — `transform_sender`, which is applied only when an
  environment is supplied.

`getSigs` then follows the lookup order of `[exec.getcomplsigs]`/3.

Three things are requirements on senders, not consequences of the
definitions, and are modeled as predicates:

* `Consistent` (`[exec.getcomplsigs]`/4): the signatures without an
  environment are a superset of those with one, differing only in error and
  stopped completions;
* `NonDependentTotal`: a sender that has signatures without an environment
  has them with every environment. The draft does not state this; see the
  definition;
* `RespectsEnvEquiv`: equivalent environment types give identical
  signatures. The draft does not state this either.

The requirement that ties signatures to behavior (`[exec.snd.concepts]`/3,
`[exec.getcomplsigs]`/5: every completion the connected operation sends is
one of the signatures for the receiver's environment) needs a receiver, so it
is `ConnectSpec.Sound` in `Connect.lean`.

Not modeled: the other conjuncts of `sender` and `sender_in` (`enable_sender`,
`get_env`, movability, `queryable<Env>`), and `MATCHING-SIG` (plain membership
is used instead).
-/

namespace StdExec

variable {S E T U : Type}

/-! ### Outcomes -/

/-- The result of evaluating `get_completion_signatures`. -/
inductive Outcome (T : Type) where
  /-- A constant expression of a valid `completion_signatures` type. -/
  | sigs (s : Sigs T)
  /-- `dependent_sender_error` was thrown. -/
  | dependent
  /-- Some other exception was thrown, or the result was not valid. -/
  | error

/-- Use the signatures of one sender to compute those of another, as an
adaptor's `get_completion_signatures` does with its child's. An exception from
the first computation propagates. -/
def Outcome.bind : Outcome T → (Sigs T → Outcome U) → Outcome U
  | .sigs s, f => f s
  | .dependent, _ => .dependent
  | .error, _ => .error

theorem Outcome.bind_eq_sigs {o : Outcome T} {f : Sigs T → Outcome U}
    {b : Sigs U} :
    o.bind f = .sigs b ↔ ∃ a, o = .sigs a ∧ f a = .sigs b := by
  cases o with
  | sigs a => simp [Outcome.bind]
  | dependent => simp [Outcome.bind]
  | error => simp [Outcome.bind]

/-- The outcome as seen when an environment was supplied: any failure is an
error. -/
def Outcome.strict : Outcome T → Outcome T
  | .sigs s => .sigs s
  | .dependent => .error
  | .error => .error

theorem Outcome.strict_ne_dependent (o : Outcome T) :
    o.strict ≠ .dependent := by
  cases o <;> simp [Outcome.strict]

theorem Outcome.strict_eq_sigs {o : Outcome T} {a : Sigs T} :
    o.strict = .sigs a ↔ o = .sigs a := by
  cases o <;> simp [Outcome.strict]

/-! ### What a sender type provides -/

/-- The compile-time facts about a family of sender types `S`, environment
*types* `E` and types `T`. Completion signatures are type information: they
are computed from the sender's type and the environment's type, never from an
environment's value. -/
structure SenderSpec (S E T : Type) where
  /-- `transform_sender(sndr, env)`. -/
  transform : S → E → S
  /-- The sender's `get_completion_signatures` member, if the call is
  well-formed. -/
  member : S → Option E → Option (Outcome T)
  /-- If the type is awaitable, its await-result type (`none` for `void`). -/
  awaitResult : S → Option E → Option (Option T)
  /-- The type `exception_ptr`. -/
  exceptionPtr : T

/-- The signatures given to an awaitable: its result as a value (no arguments
for `void`), an `exception_ptr` error, and stopped. -/
def awaitSigs (exn : T) (r : Option T) : Sigs T :=
  ⟨[.value r.toList, .error exn, .stopped], by simp⟩

namespace SenderSpec

variable (w : SenderSpec S E T)

/-- The awaitable fallback, with `els` as the outcome when the type is not
awaitable either. -/
def fallback (s : S) (env? : Option E) (els : Outcome T) : Outcome T :=
  match w.awaitResult s env? with
  | some r => .sigs (awaitSigs w.exceptionPtr r)
  | none => els

/-- `get_completion_signatures<Sndr, Env...>()`.

Without an environment: the member, else the awaitable fallback, else
*dependent*. With one, on the transformed sender: the member taking the
environment, else the member not taking one, else the awaitable fallback, else
an error; and any failure, including a member that throws
`dependent_sender_error`, is an error. -/
def getSigs (s : S) : Option E → Outcome T
  | none =>
    match w.member s none with
    | some o => o
    | none => w.fallback s none .dependent
  | some env =>
    Outcome.strict <|
      match w.member (w.transform s env) (some env) with
      | some o => o
      | none =>
        match w.member (w.transform s env) none with
        | some o => o
        | none => w.fallback (w.transform s env) (some env) .error

/-- The `is-constant` conjunct of `sender_in<Sndr, Env...>`:
`get_completion_signatures` is a constant expression. -/
def SenderIn (s : S) (env? : Option E) : Prop :=
  ∃ sigs, w.getSigs s env? = .sigs sigs

/-- `dependent_sender<Sndr>`: asked without an environment, the sender throws
`dependent_sender_error`. -/
def DependentSender (s : S) : Prop :=
  w.getSigs s none = .dependent

variable {w}

/-! ### Consequences of the lookup order -/

/-- A sender is dependent exactly when its env-less member says so, or when it
has no env-less member and is not awaitable. -/
theorem dependentSender_iff {s : S} :
    w.DependentSender s ↔
      w.member s none = some .dependent ∨
        (w.member s none = none ∧ w.awaitResult s none = none) := by
  unfold DependentSender getSigs fallback
  cases hm : w.member s none with
  | some o => simp
  | none => cases ha : w.awaitResult s none <;> simp

/-- A dependent sender does not satisfy `sender_in<Sndr>`. -/
theorem DependentSender.not_senderIn {s : S} (h : w.DependentSender s) :
    ¬ w.SenderIn s none := by
  rintro ⟨sigs, hs⟩
  unfold DependentSender at h
  rw [h] at hs
  cases hs

/-- With an environment, the answer is never *dependent*. -/
theorem getSigs_env_ne_dependent (s : S) (env : E) :
    w.getSigs s (some env) ≠ .dependent := by
  simp only [getSigs]
  exact Outcome.strict_ne_dependent _

/-- With an environment, a sender either has signatures or fails to
type-check. -/
theorem getSigs_env_cases (s : S) (env : E) :
    w.SenderIn s (some env) ∨ w.getSigs s (some env) = .error := by
  unfold SenderIn
  have h := getSigs_env_ne_dependent (w := w) s env
  cases hg : w.getSigs s (some env) with
  | sigs a => exact Or.inl ⟨a, rfl⟩
  | dependent => exact absurd hg h
  | error => exact Or.inr rfl

/-- The member that takes the environment wins. -/
theorem getSigs_of_member_env {s : S} {env : E} {o : Outcome T}
    (h : w.member (w.transform s env) (some env) = some o) :
    w.getSigs s (some env) = o.strict := by
  simp only [getSigs, h]

/-- A sender that `transform_sender` leaves alone, and that provides only the
env-less member, answers with any environment as it does with none (a
dependent answer becoming an error). In particular, if it is non-dependent its
signatures do not depend on the environment. -/
theorem getSigs_env_eq_none {s : S} {env : E} {o : Outcome T}
    (ht : w.transform s env = s) (hm : w.member s (some env) = none)
    (hn : w.member s none = some o) :
    w.getSigs s (some env) = (w.getSigs s none).strict := by
  simp only [getSigs, ht, hm, hn]

/-- A non-dependent sender that `transform_sender` leaves alone, and that
provides only the env-less member, satisfies `sender_in` for every
environment, with the same signatures. -/
theorem getSigs_env_of_nondependent {s : S} {env : E} {a : Sigs T}
    (ht : w.transform s env = s) (hm : w.member s (some env) = none)
    (hn : w.member s none = some (.sigs a)) :
    w.getSigs s (some env) = .sigs a := by
  simp only [getSigs, ht, hm, hn, Outcome.strict]

/-- An adaptor that computes its env-less signatures from its child's is
dependent exactly when the child is. -/
theorem dependentSender_adaptor {s c : S} {g : Sigs T → Sigs T}
    (h : w.member s none =
      some ((w.getSigs c none).bind fun a => .sigs (g a))) :
    w.DependentSender s ↔ w.DependentSender c := by
  have hs : w.getSigs s none =
      (w.getSigs c none).bind fun a => .sigs (g a) := by
    rw [getSigs, h]
  unfold DependentSender
  rw [hs]
  cases w.getSigs c none <;> simp [Outcome.bind]

end SenderSpec

/-! ### With and without an environment -/

/-- `b` narrows `a`: every signature of `b` is in `a`, and they have the same
value signatures. So `a` may have extra error and stopped signatures only. -/
structure Sigs.Narrows (b a : Sigs T) : Prop where
  subset : ∀ s, s ∈ b.list → s ∈ a.list
  values : ∀ ts, Completion.value ts ∈ a.list → Completion.value ts ∈ b.list

namespace Sigs.Narrows

theorem refl (a : Sigs T) : a.Narrows a :=
  ⟨fun _ h => h, fun _ h => h⟩

theorem trans {a b c : Sigs T} (h₁ : c.Narrows b) (h₂ : b.Narrows a) :
    c.Narrows a :=
  ⟨fun s h => h₂.subset s (h₁.subset s h),
   fun ts h => h₁.values ts (h₂.values ts h)⟩

/-- The value types are the same. -/
theorem valueTypes {a b : Sigs T} (h : b.Narrows a) (ts : List T) :
    ts ∈ b.valueTypes ↔ ts ∈ a.valueTypes := by
  rw [Sigs.mem_valueTypes, Sigs.mem_valueTypes]
  exact ⟨h.subset _, h.values ts⟩

/-- The error types can only shrink. -/
theorem errorTypes {a b : Sigs T} (h : b.Narrows a) (e : T)
    (he : e ∈ b.errorTypes) : e ∈ a.errorTypes := by
  rw [Sigs.mem_errorTypes] at he ⊢
  exact h.subset _ he

/-- Stopped can only disappear. -/
theorem sendsStopped {a b : Sigs T} (h : b.Narrows a)
    (hs : b.sendsStopped = true) : a.sendsStopped = true := by
  rw [Sigs.sendsStopped_iff] at hs ⊢
  exact h.subset _ hs

end Sigs.Narrows

/-- What `b` allows, any superset allows. -/
theorem Allowed.of_narrows {a b : Sigs T} {B : List (Event (Sig T)) → Prop}
    (h : Allowed b B) (hn : b.Narrows a) : Allowed a B :=
  fun tr hb c hc => hn.subset c (h tr hb c hc)

namespace SenderSpec

variable (w : SenderSpec S E T)

/-- The requirement of `[exec.getcomplsigs]`/4: when a sender has signatures
both without and with an environment, the latter narrow the former. -/
def Consistent : Prop :=
  ∀ s env a b, w.getSigs s none = .sigs a →
    w.getSigs s (some env) = .sigs b → b.Narrows a

/-- A non-dependent sender type-checks with every environment:
`sender_in<Sndr>` implies `sender_in<Sndr, Env>` for all `Env`.

The draft does not state this. `[exec.async.ops]` defines a non-dependent
sender as one whose signatures are knowable independent of an environment, and
`[exec.getcomplsigs]`/4 constrains the two answers only when both exist. It is
modeled here as a separate requirement so that what depends on it is
visible. -/
def NonDependentTotal : Prop :=
  ∀ s, w.SenderIn s none → ∀ env, w.SenderIn s (some env)

/-- Completion signatures depend on an environment type only through its
shape: equivalent environment types give identical answers.

The draft does not state this, but relies on it. `[exec.async.ops]` says a
sender type and an environment type determine the signatures. Adaptors then
compute their children's signatures with `FWD-ENV-T(Env)`, which
`[exec.snd.expos]` leaves free to denote different types in different
contexts. Those computations name a single result only if equivalent types
give the same one. -/
def RespectsEnvEquiv {Q : Type} (ty : EnvTypes E Q T) : Prop :=
  ∀ s e₁ e₂, ty.Equiv e₁ e₂ →
    w.getSigs s (some e₁) = w.getSigs s (some e₂)

variable {w}

/-- Equivalent environment types agree on whether the sender type-checks. -/
theorem RespectsEnvEquiv.senderIn_iff {Q : Type} {ty : EnvTypes E Q T}
    (h : w.RespectsEnvEquiv ty) (s : S) {e₁ e₂ : E} (he : ty.Equiv e₁ e₂) :
    w.SenderIn s (some e₁) ↔ w.SenderIn s (some e₂) := by
  unfold SenderIn
  rw [h s e₁ e₂ he]

/-- **`FWD-ENV-T` is well-defined for signatures.** Whatever type an
implementation uses for a forwarded environment, a child's signatures are the
same. -/
theorem RespectsEnvEquiv.getSigs_fwd {Q : Type} {ty : EnvTypes E Q T}
    (h : w.RespectsEnvEquiv ty) (s : S) {e e' : E}
    (he : ty.shape e' = Env.fwd ty.forwarding (ty.shape e)) :
    w.getSigs s (some e') = w.getSigs s (some (ty.fwd e)) :=
  h s e' (ty.fwd e) (EnvTypes.equiv_fwd_of_shape he)

/-- With both requirements, a non-dependent sender has, for every environment,
signatures that narrow its env-less ones. -/
theorem NonDependentTotal.narrows {s : S} {a : Sigs T}
    (ht : w.NonDependentTotal) (hc : w.Consistent)
    (ha : w.getSigs s none = .sigs a) (env : E) :
    ∃ b, w.getSigs s (some env) = .sigs b ∧ b.Narrows a := by
  obtain ⟨b, hb⟩ := ht s ⟨a, ha⟩ env
  exact ⟨b, hb, hc s env a b ha hb⟩

/-- A value completion that the env-less signatures promise is one the sender
can also be typed with in any environment: the two agree on values. -/
theorem Consistent.valueTypes {s : S} {env : E} {a b : Sigs T}
    (hc : w.Consistent) (ha : w.getSigs s none = .sigs a)
    (hb : w.getSigs s (some env) = .sigs b) (ts : List T) :
    ts ∈ b.valueTypes ↔ ts ∈ a.valueTypes :=
  (hc s env a b ha hb).valueTypes ts

end SenderSpec

end StdExec
