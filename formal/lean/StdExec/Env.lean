/-!
# Environments and queries
(models `[exec.queryable]`, `[exec.queries]`, `[exec.envs]`, and the
environment helpers of `[exec.snd.expos]`)

A queryable object is a read-only collection of key/value pairs whose keys are
query objects. We model it as a partial function from queries to values:

    Env Q β = (q : Q) → Option (β q)

`Q` is the type of query objects (a query with extra arguments counts as its
own key), `β q` is the type of value the query `q` yields, and `none` means
that `env.query(q)` is ill-formed.

Several general requirements on queries hold by construction: a query does
not depend on the constness of the queryable, is equality-preserving, and
modifies nothing.

The file covers:

* building environments: `empty` (`env<>`), `prop`, `join` (`JOIN-ENV`),
  `ofList` (`env<Envs...>`), and `fwd` (`FWD-ENV`), with their algebra;
* the three shapes that invoking a query object on an environment takes:
  `query` (the member is required), `queryD` (a default is used when the
  member is missing), and `queryElse` (another query is tried when the member
  is missing).

The last part is the type level: `EnvShape` is what an environment *type*
determines, and `EnvTypes.Equiv` relates types that answer the same queries
with the same types.

Not modeled here: `get_domain`, `get_scheduler` and
`get_completion_scheduler`, whose fallbacks go through schedulers and
completion domains.
-/

namespace StdExec

/-- A queryable object: a partial map from query objects to values. -/
def Env (Q : Type) (β : Q → Type) : Type := (q : Q) → Option (β q)

namespace Env

variable {Q : Type} {β : Q → Type}

/-! ### Building environments -/

/-- The empty environment, `env<>{}`. Every query on it is ill-formed. -/
def empty : Env Q β := fun _ => none

/-- `prop(q, v)`, or `MAKE-ENV(q, v)`: answers `q` with `v` and nothing
else. -/
def prop [DecidableEq Q] (q : Q) (v : β q) : Env Q β :=
  fun q' => if h : q' = q then some (h ▸ v) else none

/-- `JOIN-ENV(a, b)`: ask `a`; if `a` cannot answer, ask `b`. -/
def join (a b : Env Q β) : Env Q β := fun q =>
  match a q with
  | some v => some v
  | none => b q

/-- `env<Envs...>`: ask each environment in order. -/
def ofList : List (Env Q β) → Env Q β
  | [] => empty
  | e :: es => join e (ofList es)

/-- `FWD-ENV(e)`: answers only forwarding queries, as `e` does. `fq q` is
`forwarding_query(q)`. -/
def fwd (fq : Q → Bool) (e : Env Q β) : Env Q β :=
  fun q => if fq q then e q else none

/-! ### `prop` -/

@[simp] theorem prop_self [DecidableEq Q] (q : Q) (v : β q) :
    prop q v q = some v := by
  simp [prop]

theorem prop_ne [DecidableEq Q] {q q' : Q} (v : β q) (h : q' ≠ q) :
    prop q v q' = none := by
  simp [prop, h]

/-! ### `join` is a monoid, biased to the left -/

theorem join_of_some {a b : Env Q β} {q : Q} {v : β q} (h : a q = some v) :
    join a b q = some v := by
  unfold join
  rw [h]

theorem join_of_none {a b : Env Q β} {q : Q} (h : a q = none) :
    join a b q = b q := by
  unfold join
  rw [h]

theorem join_eq_none_iff {a b : Env Q β} {q : Q} :
    join a b q = none ↔ a q = none ∧ b q = none := by
  unfold join
  cases a q <;> simp

@[simp] theorem empty_join (b : Env Q β) : join empty b = b := rfl

@[simp] theorem join_empty (a : Env Q β) : join a empty = a := by
  funext q
  unfold join empty
  cases a q <;> rfl

theorem join_assoc (a b c : Env Q β) :
    join (join a b) c = join a (join b c) := by
  funext q
  unfold join
  cases a q <;> rfl

@[simp] theorem join_self (a : Env Q β) : join a a = a := by
  funext q
  unfold join
  cases a q <;> rfl

/-- Writing a property in front of an environment overrides that query... -/
theorem join_prop_self [DecidableEq Q] (q : Q) (v : β q) (e : Env Q β) :
    join (prop q v) e q = some v :=
  join_of_some (prop_self q v)

/-- ...and leaves every other query alone. -/
theorem join_prop_ne [DecidableEq Q] {q q' : Q} (v : β q) (e : Env Q β)
    (h : q' ≠ q) : join (prop q v) e q' = e q' :=
  join_of_none (prop_ne v h)

/-! ### `env<Envs...>` -/

theorem ofList_append (as bs : List (Env Q β)) :
    ofList (as ++ bs) = join (ofList as) (ofList bs) := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    show join a (ofList (as ++ bs)) = join (join a (ofList as)) (ofList bs)
    rw [ih, join_assoc]

/-- A query on `env<Envs...>` is ill-formed exactly when it is ill-formed on
every element. -/
theorem ofList_eq_none_iff {es : List (Env Q β)} {q : Q} :
    ofList es q = none ↔ ∀ e, e ∈ es → e q = none := by
  induction es with
  | nil => simp [ofList, empty]
  | cons e es ih =>
    show join e (ofList es) q = none ↔ _
    rw [join_eq_none_iff, ih]
    simp

/-- A query on `env<Envs...>` is answered by the first element that can
answer it. -/
theorem ofList_first {pre post : List (Env Q β)} {e : Env Q β} {q : Q}
    {v : β q} (hpre : ∀ e', e' ∈ pre → e' q = none) (he : e q = some v) :
    ofList (pre ++ e :: post) q = some v := by
  rw [ofList_append]
  rw [join_of_none (ofList_eq_none_iff.2 hpre)]
  exact join_of_some he

/-! ### `FWD-ENV` -/

variable (fq : Q → Bool)

theorem fwd_of_forwarding (e : Env Q β) {q : Q} (h : fq q = true) :
    fwd fq e q = e q := by
  simp [fwd, h]

theorem fwd_of_not_forwarding (e : Env Q β) {q : Q} (h : fq q = false) :
    fwd fq e q = none := by
  simp [fwd, h]

@[simp] theorem fwd_empty : fwd fq (empty : Env Q β) = empty := by
  funext q
  unfold fwd empty
  cases fq q <;> rfl

/-- Forwarding twice is forwarding once. -/
@[simp] theorem fwd_fwd (e : Env Q β) : fwd fq (fwd fq e) = fwd fq e := by
  funext q
  unfold fwd
  cases fq q <;> rfl

/-- Forwarding distributes over `JOIN-ENV`. -/
theorem fwd_join (a b : Env Q β) :
    fwd fq (join a b) = join (fwd fq a) (fwd fq b) := by
  funext q
  simp only [fwd, join]
  cases h : fq q <;> simp

/-! ### Invoking a query object

The expression `q(env)` is not always `env.query(q)`: some query objects
supply an answer when the member is missing. Three shapes occur.

* `query`: the member is required. `get_allocator`, `get_start_scheduler`,
  `get_delegation_scheduler`.
* `queryD`: a default is used when the member is missing. `get_stop_token`
  (default `never_stop_token{}`); `get_env` (default `env<>{}`).
* `queryElse`: another query is tried when the member is missing.
  `get_scheduler_allocator` (falls back to `get_allocator`).

In every shape, if `env.query(q)` is well-formed then `q(env)` is that value
(`[exec.queryable.general]`/5): `query_of_member`, `queryD_of_member`,
`queryElse_of_member`. -/

/-- `q(env)` where the member is required. -/
def query (e : Env Q β) (q : Q) : Option (β q) := e q

/-- `q(env)` where `d` is used if `env.query(q)` is ill-formed. -/
def queryD (e : Env Q β) (q : Q) (d : β q) : β q := (e q).getD d

/-- `q(env)` where `q'` is tried if `env.query(q)` is ill-formed. `coe`
converts the answer to `q'` into an answer to `q`. -/
def queryElse (e : Env Q β) (q q' : Q) (coe : β q' → β q) : Option (β q) :=
  match e q with
  | some v => some v
  | none => (e q').map coe

theorem query_of_member {e : Env Q β} {q : Q} {v : β q} (h : e q = some v) :
    query e q = some v := h

theorem queryD_of_member {e : Env Q β} {q : Q} {v : β q} (d : β q)
    (h : e q = some v) : queryD e q d = v := by
  simp [queryD, h]

theorem queryElse_of_member {e : Env Q β} {q q' : Q} {v : β q}
    (coe : β q' → β q) (h : e q = some v) :
    queryElse e q q' coe = some v := by
  simp [queryElse, h]

/-! #### Queries through `FWD-ENV`

A forwarding query sees through `FWD-ENV`. A non-forwarding query sees
nothing, so a defaulted one yields its default. -/

theorem query_fwd (e : Env Q β) {q : Q} (h : fq q = true) :
    query (fwd fq e) q = query e q :=
  fwd_of_forwarding fq e h

theorem queryD_fwd (e : Env Q β) {q : Q} (d : β q) (h : fq q = true) :
    queryD (fwd fq e) q d = queryD e q d := by
  simp [queryD, fwd_of_forwarding fq e h]

theorem queryD_fwd_of_not_forwarding (e : Env Q β) {q : Q} (d : β q)
    (h : fq q = false) : queryD (fwd fq e) q d = d := by
  simp [queryD, fwd_of_not_forwarding fq e h]

theorem queryElse_fwd (e : Env Q β) {q q' : Q} (coe : β q' → β q)
    (h : fq q = true) (h' : fq q' = true) :
    queryElse (fwd fq e) q q' coe = queryElse e q q' coe := by
  simp [queryElse, fwd_of_forwarding fq e h, fwd_of_forwarding fq e h']

/-! #### Queries through `JOIN-ENV` -/

theorem queryD_join (a b : Env Q β) (q : Q) (d : β q) :
    queryD (join a b) q d = queryD a q (queryD b q d) := by
  unfold queryD join
  cases a q <;> rfl

/-- A property written in front of an environment is what a defaulted query
finds. -/
theorem queryD_join_prop [DecidableEq Q] (q : Q) (v d : β q) (e : Env Q β) :
    queryD (join (prop q v) e) q d = v :=
  queryD_of_member d (join_prop_self q v e)

/-- A fallback query consults the joined environment for `q` before it
consults anything for `q'`. So an answer to `q` in the *second* environment
wins over an answer to `q'` in the *first*.

For `get_scheduler_allocator`: joining an environment that sets only
`get_allocator` in front of one that sets `get_scheduler_allocator` leaves the
scheduler allocator unchanged. -/
theorem queryElse_join_right {a b : Env Q β} {q q' : Q} {v : β q}
    (coe : β q' → β q) (ha : a q = none) (hb : b q = some v) :
    queryElse (join a b) q q' coe = some v := by
  apply queryElse_of_member
  rw [join_of_none ha]
  exact hb

/-- When neither environment answers `q`, a fallback query on the join is the
join's answer to `q'`. -/
theorem queryElse_join_fallback {a b : Env Q β} {q q' : Q}
    (coe : β q' → β q) (ha : a q = none) (hb : b q = none) :
    queryElse (join a b) q q' coe = (join a b q').map coe := by
  unfold queryElse
  rw [join_eq_none_iff.2 ⟨ha, hb⟩]

end Env

/-! ### Environment types

Everything above is about environment *values*. What a sender's completion
signatures can depend on is an environment's *type*, and all a type says is,
for each query, whether it is well-formed and what type its answer has. That
is an `EnvShape`: an environment whose "values" are types. So `join`, `fwd`
and the rest apply to shapes as they are, and model `JOIN-ENV` and
`FWD-ENV-T` at the level of types.

Two distinct environment types can have the same shape: they answer the same
queries with the same types. Such types are *equivalent* (`EnvTypes.Equiv`).
This matters because the draft's `FWD-ENV`, `MAKE-ENV` and `JOIN-ENV` do not
denote unique types (`[exec.snd.expos]`), so anything computed from "the"
type `FWD-ENV-T(Env)` is well-defined only if it is the same for all
equivalent types. -/

/-- What an environment type determines: for each query, the type of the
answer, or `none` if the query is ill-formed. -/
abbrev EnvShape (Q T : Type) := Env Q (fun _ => T)

namespace Env

variable {Q T : Type} {β : Q → Type}

/-- The shape of an environment value, where `typeOf q v` is the type of the
answer `v` to the query `q`. -/
def shapeOf (typeOf : ∀ q, β q → T) (e : Env Q β) : EnvShape Q T :=
  fun q => (e q).map (typeOf q)

theorem shapeOf_empty (typeOf : ∀ q, β q → T) :
    shapeOf typeOf (empty : Env Q β) = empty := rfl

/-- The type of `FWD-ENV(e)` is `FWD-ENV-T` of the type of `e`. -/
theorem shapeOf_fwd (typeOf : ∀ q, β q → T) (fq : Q → Bool) (e : Env Q β) :
    shapeOf typeOf (fwd fq e) = fwd fq (shapeOf typeOf e) := by
  funext q
  simp only [shapeOf, fwd]
  cases h : fq q <;> simp

/-- The type of `JOIN-ENV(a, b)` is the join of the types. -/
theorem shapeOf_join (typeOf : ∀ q, β q → T) (a b : Env Q β) :
    shapeOf typeOf (join a b) = join (shapeOf typeOf a) (shapeOf typeOf b) := by
  funext q
  simp only [shapeOf, join]
  cases a q <;> rfl

end Env

/-- A family of environment types `E`. Distinct members of `E` are distinct
types, which may nevertheless have the same shape. -/
structure EnvTypes (E Q T : Type) where
  /-- The queries an environment of this type answers, and the types of the
  answers. -/
  shape : E → EnvShape Q T
  /-- `forwarding_query(q)`. -/
  forwarding : Q → Bool
  /-- `FWD-ENV-T`: some type whose shape is the forwarded shape. -/
  fwd : E → E
  shape_fwd : ∀ e, shape (fwd e) = Env.fwd forwarding (shape e)

namespace EnvTypes

variable {E Q T : Type} (ty : EnvTypes E Q T)

/-- Two environment types are equivalent when they answer the same queries
with the same types. -/
def Equiv (e₁ e₂ : E) : Prop := ty.shape e₁ = ty.shape e₂

variable {ty}

theorem Equiv.refl (e : E) : ty.Equiv e e := rfl

theorem Equiv.symm {e₁ e₂ : E} (h : ty.Equiv e₁ e₂) : ty.Equiv e₂ e₁ :=
  Eq.symm h

theorem Equiv.trans {e₁ e₂ e₃ : E} (h₁ : ty.Equiv e₁ e₂)
    (h₂ : ty.Equiv e₂ e₃) : ty.Equiv e₁ e₃ :=
  Eq.trans h₁ h₂

/-- Equivalent types agree on which queries are ill-formed... -/
theorem Equiv.illFormed_iff {e₁ e₂ : E} (h : ty.Equiv e₁ e₂) (q : Q) :
    ty.shape e₁ q = none ↔ ty.shape e₂ q = none := by
  unfold Equiv at h
  rw [h]

/-- ...and, where a query is well-formed, on the type of its answer. -/
theorem Equiv.wellFormed_iff {e₁ e₂ : E} (h : ty.Equiv e₁ e₂) (q : Q)
    (t : T) : ty.shape e₁ q = some t ↔ ty.shape e₂ q = some t := by
  unfold Equiv at h
  rw [h]

/-- Equivalence is exactly agreement, query by query, on ill-formedness and
on the answer's type. -/
theorem equiv_iff {e₁ e₂ : E} :
    ty.Equiv e₁ e₂ ↔
      ∀ q, (ty.shape e₁ q = none ↔ ty.shape e₂ q = none) ∧
        ∀ t, ty.shape e₁ q = some t ↔ ty.shape e₂ q = some t := by
  constructor
  · intro h q
    exact ⟨h.illFormed_iff q, h.wellFormed_iff q⟩
  · intro h
    unfold Equiv
    funext q
    cases h₁ : ty.shape e₁ q with
    | none => exact ((h q).1.1 h₁).symm
    | some t => exact (((h q).2 t).1 h₁).symm

/-- Forwarding equivalent types gives equivalent types. -/
theorem Equiv.fwd {e₁ e₂ : E} (h : ty.Equiv e₁ e₂) :
    ty.Equiv (ty.fwd e₁) (ty.fwd e₂) := by
  unfold Equiv at h ⊢
  rw [ty.shape_fwd, ty.shape_fwd, h]

/-- Any type with the forwarded shape is equivalent to `FWD-ENV-T`. -/
theorem equiv_fwd_of_shape {e e' : E}
    (h : ty.shape e' = Env.fwd ty.forwarding (ty.shape e)) :
    ty.Equiv e' (ty.fwd e) := by
  unfold Equiv
  rw [h, ty.shape_fwd]

end EnvTypes

end StdExec
