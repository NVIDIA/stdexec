import StdExec.TokenType

/-!
# The signature rules that were left

`[exec.into.variant]`, `[exec.when.all]`/18-19, `[exec.bulk]`/7-8,
`[exec.spawn.future]`/7-8, /20, `[exec.as.awaitable]`/7.

Five small pieces that the earlier signature modules skipped.

* **`into_variant` without an environment** (`St.intoVariantFix`), with the
  fix of #395. It preserves the superset rule if the child's variant type
  does not depend on the environment (`St.intoVariantFix_sup`), and not in
  general (`exIVFix_not_sup`): the value it sends is one type computed from
  the *set* of the child's value signatures, so a child with fewer value
  signatures in some environment gives a different value signature there,
  not a subset.
* **`when_all_with_variant`** (`St.whenAllWithVariant`,
  `St.whenAllWithVariantFix`): `when_all` over `into_variant` of each child.
  It inherits both results.
* **`bulk_unchunked`** (`St.bulkUnchunked`): `f` is called with one index.
  Its *`check-types`* tests that call, so it needs no change (#384 is about
  `bulk_chunked`).
* **The `spawn_future` call** (`spawnFutureCall`): the spawned sender is
  `write_env(stop-when(token.wrap(sndr), ssource.get_token()), senv)`,
  asked for its signatures in `env<>` and connected to a receiver whose
  environment is `env<>`. So the wrapped sender sees the state's own stop
  token, fused with nothing (`exSpawnCall`).
* **`as_awaitable`'s alternatives** (`asAwaitableAlt`, `coAwait`): the
  order of `[exec.as.awaitable]`/7. An expression that is both an awaitable
  and a sender is awaited as itself (`coAwait_self`); only an expression
  that is not an awaiter goes through *`sender-awaitable`*
  (`coAwait_sender`).

## Baseline

The draft as amended by the resolutions filed in `cplusplus/sender-receiver`:
#384 for `bulk`, #395 for signatures without an environment, #396 for
`when_all`'s value completion, #401 for `into_variant`'s check is *not*
assumed (the check is as drafted).

## Not modeled

`senv` is taken not to write a stop token. The type of `ssource` is
unspecified, so the token the spawned sender sees is a parameter.
`get_await_completion_adaptor` is folded into whether the adapted sender
has an `as_awaitable` member.
-/

namespace StdExec
namespace CS

variable {T E : Type}

/-! ### `into_variant` without an environment -/

section IntoVariantFix

variable [DecidableEq T] (ti : TyInfo T) (tc : TyCon T)

/-- The value part of what `into_variant` evaluates, for the variant type
`v` and the child's value completions `vs`. -/
def ivHead (v : T) (vs : List (Op T)) : List (Op T) :=
  match vs with
  | [] => []
  | _ :: _ =>
    .value [⟨v, .val⟩] ::
      (if vs.all (nothrowOp ti) then [] else [exnOp ti.exn])

theorem ivOps_eq (ops : List (Op T)) :
    ivOps ti tc ops =
      ivHead ti (variantOf tc ops) (valueOps ops) ++
        ops.filter (fun o => !decide (o.tag = .value)) := by
  unfold ivOps ivHead
  cases valueOps ops <;> rfl

omit [DecidableEq T] in
theorem ivHead_sub (v : T) {a b : List (Op T)} (hab : Sub a b) :
    Sub (ivHead ti v a) (ivHead ti v b) := by
  cases a with
  | nil => exact fun o ho => by cases ho
  | cons x xs =>
    cases b with
    | nil =>
      obtain ⟨o', ho', -⟩ := hab x (List.mem_cons_self ..)
      cases ho'
    | cons y ys =>
      show Sub ([_] ++ _) ([_] ++ _)
      refine Sub.append (Sub.refl _) (sub_ite_nil ?_)
      intro h
      exact all_of_sub hab
        (fun o o' hm h => (nothrowOp_matching ti hm).trans h) h

/-- **What `into_variant` does is monotone in what its child does, as long
as the variant type stays the same.** -/
theorem ivOps_sub {cE c0 : List (Op T)} (h : Sub cE c0)
    (hv : variantOf tc cE = variantOf tc c0) :
    Sub (ivOps ti tc cE) (ivOps ti tc c0) := by
  rw [ivOps_eq, ivOps_eq, hv]
  refine Sub.append (ivHead_sub ti _ ?_) ?_
  · intro o ho
    exact valueOps_sub h ho
  · intro x hx
    rw [List.mem_filter] at hx
    obtain ⟨o', ho', hm⟩ := h x hx.1
    refine ⟨o', List.mem_filter.2 ⟨ho', ?_⟩, hm⟩
    rw [← hm.tag]
    exact hx.2

variable (fwd : E → E)

/-- The `check-types` of `into_variant`, as drafted. -/
def ivCheck (c : St E T) (e? : Option E) : Check :=
  chk (c.ask (e?.map fwd)) (fun ops => .ofBool (ops.all (copyOK ti)))

/-- `into_variant(c)` with the fix of #395: without an environment, what it
does over the child's signatures without one. -/
def St.intoVariantFix (c : St E T) : St E T :=
  .basicFix (ivCheck ti fwd c) (ivOps ti tc c.ndOps)
    (fun e => ivOps ti tc ((c.wd (fwd e)).getD []))

/-- **With the fix, `into_variant` preserves the superset rule if the
child's variant type is the same in every environment.** -/
theorem St.intoVariantFix_sup {c : St E T} (hc : c.Sup)
    (hv : ∀ c0 e ce, c.nd = .sigs c0 → c.wd (fwd e) = some ce →
      variantOf tc ce = variantOf tc c0) :
    (St.intoVariantFix ti tc fwd c).Sup := by
  intro ops0 h0 e
  obtain ⟨hck, rfl⟩ := St.basicFix_nd h0
  obtain ⟨co, hco, hp⟩ := chk_ok hck
  have hcnd : c.nd = .sigs co := hco
  obtain ⟨ce, hce, hcsub⟩ := hc co hcnd (fwd e)
  have hpe : ce.all (copyOK ti) = true :=
    all_of_sub hcsub (fun o o' hm h => (copyOK_matching ti hm).trans h)
      (Check.ofBool_ok.1 hp)
  have hcke : ivCheck ti fwd c (some e) = .ok := by
    unfold ivCheck
    simp only [Option.map, St.ask, hce, chk]
    exact Check.ofBool_ok.2 hpe
  refine ⟨_, St.basicFix_wd hcke, ?_⟩
  simp only [hce, Option.getD, St.ndOps, hcnd]
  exact ivOps_sub ti tc hcsub (hv co e ce hcnd hce)

/-! ### `when_all_with_variant` -/

variable (env0 : E) (wa : E → E)

/-- **`[exec.when.all]`/18-19.** `when_all_with_variant(cs...)`, lowered to
`when_all(into_variant(cs)...)` whatever the environment. It has no
*`check-types`* of its own. -/
def St.whenAllWithVariant (cs : List (St E T)) : St E T :=
  .lowered env0 (defaultCheck0 cs)
    (fun _ => some (St.whenAll ti env0 wa waValueFix
      (cs.map (St.intoVariant ti tc env0 fwd))))

/-- The same with the fix of #395. -/
def St.whenAllWithVariantFix (cs : List (St E T)) : St E T :=
  .loweredFix (defaultCheck0 cs)
    (St.whenAllFix ti wa (cs.map (St.intoVariantFix ti tc fwd)))

/-- It preserves the superset rule if `into_variant` of each child does. -/
theorem St.whenAllWithVariantFix_sup {cs : List (St E T)}
    (hcs : ∀ c, c ∈ cs → (St.intoVariantFix ti tc fwd c).Sup) :
    (St.whenAllWithVariantFix ti tc fwd wa cs).Sup := by
  apply St.loweredFix_sup
  apply St.whenAllFix_sup
  intro c hc
  obtain ⟨c', hc', rfl⟩ := List.mem_map.1 hc
  exact hcs c' hc'

end IntoVariantFix

/-! ### `bulk_unchunked` -/

section BulkUnchunked

variable (exn : T) (f : Fn T)

/-- The arguments `f` is called with: one index, then the values as
lvalues. -/
def bulkArgs1 (shape : T) (o : Op T) : List (T × Bool) :=
  (shape, false) :: o.args.map fun q => (q.base, true)

/-- **`[exec.bulk]`/7.** `impls-for<bulk_unchunked_t>::complete` on one
child completion. -/
def bulkOp1 (shape : T) (o : Op T) : List (Op T) :=
  if o.tag = .value then
    match f.call (bulkArgs1 shape o) with
    | some (_, nt) => o :: (if nt then [] else [exnOp exn])
    | none => []
  else [o]

/-- **`[exec.bulk]`/8.** Its `check-types`: `f` is callable with one index
and the values. -/
def bulkOK1 (shape : T) (o : Op T) : Bool :=
  !decide (o.tag = .value) || (f.call (bulkArgs1 shape o)).isSome

variable (env0 : E) (fwd : E → E)

/-- `bulk_unchunked(c, policy, shape, f)`. -/
def St.bulkUnchunked (shape : T) (c : St E T) : St E T :=
  .basic env0
    (fun e? => chk (c.ask (e?.map fwd))
      (fun ops => .ofBool (ops.all (bulkOK1 f shape))))
    (fun e => ((c.wd (fwd e)).getD []).flatMap (bulkOp1 exn f shape))

/-- The check passes exactly when `complete` can be formed for every value
completion: what is tested is the call that is made. -/
theorem bulkOK1_iff (shape : T) (o : Op T) (ht : o.tag = .value) :
    bulkOK1 f shape o = true ↔ bulkOp1 exn f shape o ≠ [] := by
  unfold bulkOK1 bulkOp1
  simp only [ht, decide_true, Bool.not_true, Bool.false_or, ↓reduceIte]
  cases f.call (bulkArgs1 shape o) with
  | none => simp
  | some r => simp

end BulkUnchunked

/-! ### The `spawn_future` call -/

section SpawnCall

variable (ti : TyInfo T) (fz : Bool)

/-- **`[exec.spawn.future]`/7-8.** The sender the state connects:
`write_env(stop-when(wrapped, ssource.get_token()), senv)`. Its receiver's
environment is `env<>`, so the wrapped sender is shown `src`, the state's
own token, whatever anyone else's is. -/
def spawnedSndr (src : Tok) (wrapped : St Tok T) : St Tok T :=
  St.writeEnv .never (tokStopWhen src) wrapped

/-- **`[exec.spawn.future]`/8, /20.** `spawn_future(sndr, token)`: `wrap` is
`token.wrap`. Ill-formed if the spawned sender has no signatures in `env<>`;
otherwise the sender of `TokenType.lean` over those signatures. -/
def spawnFutureCall (wrap : St Tok T → St Tok T) (src : Tok)
    (c : St Tok T) : Option (St Tok T) :=
  ((spawnedSndr src (wrap c)).wd .never).map (futSndr ti fz)

end SpawnCall

/-! ### `as_awaitable`'s alternatives -/

section AsAwaitableAlt

variable [DecidableEq T] (tc : TyCon T)

/-- What `[exec.as.awaitable]`/7 asks of an expression. Each result is what
`co_await` yields: `none` inside is `void`. -/
structure AwExpr (T : Type) where
  /-- `expr.as_awaitable(p)` is well-formed. -/
  member : Option (Option (QT T))
  /-- *`adapt-for-await-completion`*`(transform_sender(expr,
  get_env(p))).as_awaitable(p)` is well-formed. -/
  adapted : Option (Option (QT T))
  /-- *`GET-AWAITER`*`(expr)` satisfies *`is-awaiter`*`<Promise>`. -/
  awaiter : Option (Option (QT T))
  /-- `sender_in<Expr, env_of_t<Promise>>`: its signatures there. -/
  sigs : Option (List (Op T))

/-- The five alternatives, in order. -/
inductive AwAlt where
  | member
  | adapted
  | self
  | senderAwaitable
  | fallback
  deriving DecidableEq

/-- `sender_in` holds and *`single-sender-value-type`* is well-formed. -/
def AwExpr.senderOK (x : AwExpr T) : Bool :=
  match x.sigs with
  | some ops => (awaitResult tc ops).isSome
  | none => false

/-- **`[exec.as.awaitable]`/7.** Which alternative is taken. -/
def asAwaitableAlt (x : AwExpr T) : AwAlt :=
  if x.member.isSome then .member
  else if x.adapted.isSome && x.senderOK tc then .adapted
  else if x.awaiter.isSome then .self
  else if x.senderOK tc then .senderAwaitable
  else .fallback

/-- What `co_await as_awaitable(expr, p)` yields; `none` if it is
ill-formed. -/
def coAwait (x : AwExpr T) : Option (Option (QT T)) :=
  match asAwaitableAlt tc x with
  | .member => x.member
  | .adapted => x.adapted
  | .self => x.awaiter
  | .senderAwaitable => x.sigs.bind (awaitResult tc)
  | .fallback => none

/-- **An awaitable with no `as_awaitable` member is awaited as itself**,
whether or not it is also a sender: its result keeps its reference. -/
theorem coAwait_self {x : AwExpr T} (hm : x.member = none)
    (ha : x.adapted = none) {r : Option (QT T)} (hw : x.awaiter = some r) :
    coAwait tc x = some r := by
  simp [coAwait, asAwaitableAlt, hm, ha, hw]

/-- **Only what is not an awaiter goes through *`sender-awaitable`***. -/
theorem coAwait_sender {x : AwExpr T} (hm : x.member = none)
    (ha : x.adapted = none) (hw : x.awaiter = none) {ops : List (Op T)}
    (hs : x.sigs = some ops) : coAwait tc x = awaitResult tc ops := by
  unfold coAwait asAwaitableAlt AwExpr.senderOK
  simp only [hm, ha, hw, hs, Option.isSome_none, Bool.false_eq_true,
    ↓reduceIte, Bool.false_and]
  cases h : awaitResult tc ops <;> simp [h]

end AsAwaitableAlt

/-! ### Examples -/

/-- A sender whose value signatures depend on the environment: `int` or
`shape` where stop can be requested, `int` only where it cannot. It obeys
the superset rule. -/
def exVary : St Bool Ty2 where
  nd := .sigs [.value [⟨.int, .rref⟩], .value [⟨.shape, .rref⟩]]
  wd e := some (if e then [.value [⟨.int, .rref⟩], .value [⟨.shape, .rref⟩]]
    else [.value [⟨.int, .rref⟩]])

theorem exVary_sup : exVary.Sup := by
  intro ops0 h e
  have : ops0 = [.value [⟨.int, .rref⟩], .value [⟨.shape, .rref⟩]] := by
    injection h with h
    exact h.symm
  subst this
  cases e
  · exact ⟨_, rfl, by decide⟩
  · exact ⟨_, rfl, by decide⟩

/-- **`into_variant` over it breaks the superset rule even with the fix.**
Without an environment the value is a `variant` of two alternatives; where
stop cannot be requested it is `variant<tuple<int>>`, another type. -/
theorem exIVFix_not_sup :
    ¬ (St.intoVariantFix exTi2 exTc id exVary).Sup := by
  intro h
  obtain ⟨opsE, hw, hs⟩ := h _ rfl false
  have hE : opsE =
      ((St.intoVariantFix exTi2 exTc id exVary).wd false).getD [] := by
    rw [hw]
    rfl
  subst hE
  exact absurd hs (by decide)

/-- Over `just(0)` it holds: the variant type is the same everywhere. -/
theorem exIVFix_sup :
    (St.intoVariantFix exTi2 exTc id (St.just false [.int])).Sup :=
  St.intoVariantFix_sup exTi2 exTc id (St.just_sup false _) (by
    intro c0 e ce h0 he
    have h0' : c0 = [.value [⟨.int, .rref⟩]] := by
      injection h0 with h
      exact h.symm
    have he' : ce = [.value [⟨.int, .rref⟩]] := by
      injection he with h
      exact h.symm
    rw [h0', he'])

/-- `when_all_with_variant(just(0), just(0))`. -/
theorem exWAV_wd :
    (St.whenAllWithVariantFix exTi2 exTc id id
        [St.just false [.int], St.just false [.int]]).wd false =
      some [.value [⟨.varInt, .rref⟩, ⟨.varInt, .rref⟩]] := by
  decide

/-- As drafted and with the fix it is the same sender with an
environment. -/
theorem exWAV_same (e : Bool) :
    (St.whenAllWithVariant exTi2 exTc id false id
        [St.just false [.int], St.just false [.int]]).wd e =
      (St.whenAllWithVariantFix exTi2 exTc id id
        [St.just false [.int], St.just false [.int]]).wd e := by
  cases e <;> decide

/-- A function callable with one index and an `int`, which can throw. -/
def exF1 : Fn Ty2 where
  call
    | [(.shape, _), (.int, true)] => some (none, false)
    | _ => none

/-- `bulk_unchunked(just(0), par, n, f)` forwards the value and adds
`exception_ptr`. -/
theorem exBulk1_wd :
    (St.bulkUnchunked .exn exF1 false id .shape
        (St.just false [.int])).wd false =
      some [.value [⟨.int, .rref⟩], .error ⟨.exn, .val⟩] := by
  decide

/-- The same function is rejected by `bulk_chunked`, which calls it with two
bounds (#384). -/
theorem exBulk1_chunked :
    (St.bulkChunked .exn exF1 false id .shape
        (St.just false [.int])).wd false = none := by
  decide

/-- `spawn_future(schedule(sch), scope_token)` over a `run_loop`, with a
counting scope: the schedule-sender sees a stoppable token, so the future
has the stopped completion and the value. -/
theorem exSpawnCall (fz : Bool) :
    (spawnFutureCall exTi2 fz St.scoped .inplace
        (rlSndr (T := Ty2))).map (·.wd .never) =
      some (some [.stopped, .value [], .stopped]) := by
  cases fz <;> decide

/-- An awaitable that yields `int&` and is also a sender. -/
def exAwRef : AwExpr Ty2 :=
  ⟨none, none, some (some ⟨.int, .lref⟩), some exAwaitRef⟩

/-- Awaited directly it yields `int&`: the third alternative. -/
theorem exAwRef_self :
    asAwaitableAlt exTc exAwRef = .self ∧
      coAwait exTc exAwRef = some (some ⟨.int, .lref⟩) := by
  decide

/-- Wrapped in a sender adaptor (as `affine` does in a `task` with a
scheduler other than `inline_scheduler`) it is no longer an awaiter, and
yields `int`: the fourth alternative. This is #407. -/
theorem exAwRef_wrapped :
    asAwaitableAlt exTc { exAwRef with awaiter := none } =
        .senderAwaitable ∧
      coAwait exTc { exAwRef with awaiter := none } =
        some (some ⟨.int, .val⟩) := by
  decide

end CS
end StdExec
