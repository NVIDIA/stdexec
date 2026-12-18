import StdExec.SigTransform

/-!
# The completion signatures of the remaining algorithms

Continues `AlgoSigs.lean` with `write_env`/`unstoppable`, `into_variant`,
`bulk_chunked`, `associate`, and the algorithms that exist only through what
`transform_sender` lowers them to: `starts_on`, `on`, `affine`,
`stopped_as_error`, `stopped_as_optional` and `bulk`. It also has what
`sync_wait` asks of a sender.

## Lowered algorithms

`St.lowered` is the join of `SigTransform.lean` for an algorithm whose
`transform_sender` gives another sender expression: `lo e` is the lowered
sender for the environment `e`, `none` if there is none (the lowering is
*`not-a-sender`*, or is ill-formed).

* With an environment, `get_completion_signatures` asks the lowered sender,
  so the algorithm's own `check-types` is not evaluated at all.
* Without one, nothing is lowered: the algorithm's own `check-types` decides
  whether it is dependent, and the signatures are those of the operation in
  `env<>`, which is the lowered sender for `env<>` connected there.

The lowered senders are built from the adaptors of `AlgoSigs.lean`, so their
signatures are computed, not given.

## Baseline

As `AlgoSigs.lean` (cplusplus/sender-receiver#360, #361), with #384 for the
`check-types` of `bulk_chunked`.

## Results

* **`affine` has the problem of `on`** (#398). Neither has a `check-types` of
  its own, and both lower to a `continues_on` back to
  `get_start_scheduler(env)`. Over a non-dependent sender they are not
  dependent senders, and in `env<>` there is nothing to lower to
  (`exOn_nd2`, `exAffine_nd`). With an environment that has a start
  scheduler both are fine (`exOn_wd2`, `exAffine_wd`).
* **`stopped_as_optional` needs `MATCHING-SIG` to have one value signature.**
  Its value completion is `set_value(rcvr, optional<V>(...))`, a prvalue,
  from `then`, and `set_value(rcvr, std::move(o))`, an xvalue, from
  `just(optional<V>())`. Those are two function types and one signature
  (`exSAO_ops`, `exSAO_one`), so `sync_wait` accepts it only if matching
  operations give one template argument, as #394 proposes
  (`exSAO_syncWait`). Read with one argument for each function type it has
  two value signatures (`exSAO_literal`).
* **`sync_wait` accepts `when_all` over a child that has no value
  completion**, as drafted (`exWA_syncWait_draft`), and rejects it with the
  fix of #396 (`exWA_syncWait_fix`).
* **`into_variant` tests more than it uses.** Its `check-types` requires
  every result datum to be decay-copyable, errors included, and it only
  forwards errors (`exIV_error`).
* **A lowered algorithm that the model cannot fault**: `starts_on`,
  `stopped_as_error` and `bulk` lower without reading the environment, so
  the operation in `env<>` exists whenever the one in `e` does
  (`exStartsOn_nd`, `exStartsOn_wd`, `exBulk_nd`). `starts_on` asks its
  child without an environment although it connects it where
  `get_start_scheduler` is answered, so
  `starts_on(sch, read_env(get_start_scheduler))` is reported as dependent
  (`exStartsOn_dep`). That is cautious, not wrong.
* **With the fix of #395**, a lowering that does not read the environment
  can answer without one by asking the lowered sender without one
  (`St.loweredFix`), and that preserves the superset rule
  (`St.loweredFix_sup`).

## Limits

* `St.lowered` assumes the lowered sender is not transformed again, which is
  `TSpec.getSigs_connect` for an idempotent `transform_sender`. That holds
  for every lowering here.
* `affine`'s `infallible-scheduler` mandate and the `affine()` member of the
  child are not modeled; `associate` is only "the child, or stopped".
* The types `optional<V>` and `variant<...>` are given by a `TyCon`, with no
  claim that they are distinct for distinct arguments.
-/

namespace StdExec
namespace CS

variable {T E : Type}

/-! ### Lowering -/

/-- The `check-types` of `default-impls` without an environment: each child
is asked without one. -/
def defaultCheck0 (cs : List (St E T)) : Check :=
  checkAll (cs.map fun c =>
    match c.nd with
    | .sigs _ => .ok
    | .dependent => .dependent
    | .ill => .fails)

/-- An algorithm that `transform_sender` lowers to `lo e`. `check0` is its
own `check-types` without an environment. -/
def St.lowered (env0 : E) (check0 : Check) (lo : E → Option (St E T)) :
    St E T where
  nd :=
    match check0 with
    | .ok =>
      match lo env0 with
      | some s => ansOf (s.wd env0)
      | none => .ill
    | .dependent => .dependent
    | .fails => .ill
  wd e := (lo e).bind (·.wd e)

/-- With the fix of #395, for a lowering `s` that does not depend on the
environment: without one, the lowered sender is asked without one. -/
def St.loweredFix (check0 : Check) (s : St E T) : St E T where
  nd :=
    match check0 with
    | .ok => s.nd
    | .dependent => .dependent
    | .fails => .ill
  wd e := s.wd e

/-- **It preserves the superset rule.** -/
theorem St.loweredFix_sup {check0 : Check} {s : St E T} (hs : s.Sup) :
    (St.loweredFix check0 s).Sup := by
  intro ops0 h0 e
  unfold St.loweredFix at h0
  simp only at h0
  cases hc : check0 <;> rw [hc] at h0 <;> simp at h0
  exact hs ops0 h0 e

/-! ### `write_env`, `unstoppable` -/

/-- `write_env(c, env)`: the child is checked and connected in the joined
environment. Without an environment it is asked without one. -/
def St.writeEnv (env0 : E) (join : E → E) (c : St E T) : St E T :=
  .basic env0 (fun e? => chk (c.ask (e?.map join)) (fun _ => .ok))
    (fun e => (c.wd (join e)).getD [])

/-! ### `into_variant` -/

/-- The types the model needs names for. -/
structure TyCon (T : Type) where
  /-- `optional<V>`. -/
  optional : T → T
  /-- `decayed-tuple<Ts...>`. -/
  tuple : List T → T
  /-- `variant<decayed-tuple<Ts...>...>`, duplicates removed. -/
  variant : List (List T) → T

section IntoVariant

variable [DecidableEq T] (ti : TyInfo T) (tc : TyCon T)

/-- `value_types_of_t` of the child. -/
def variantOf (ops : List (Op T)) : T :=
  tc.variant (dedup ((valueOps ops).map fun o => o.args.map (·.base)))

/-- What `into_variant` potentially evaluates: for a value completion,
`TRY-SET-VALUE(rcvr, variant_type(decayed-tuple{args...}))`; everything else
is forwarded. -/
def ivOps (ops : List (Op T)) : List (Op T) :=
  (match valueOps ops with
    | [] => []
    | _ :: _ =>
      .value [⟨variantOf tc ops, .val⟩] ::
        (if (valueOps ops).all (nothrowOp ti) then [] else [exnOp ti.exn])) ++
    ops.filter (fun o => !decide (o.tag = .value))

variable (env0 : E) (fwd : E → E)

/-- `into_variant(c)`. Its `check-types` is
`decay-copyable-result-datums`, on every signature. -/
def St.intoVariant (c : St E T) : St E T :=
  .basic env0
    (fun e? => chk (c.ask (e?.map fwd))
      (fun ops => .ofBool (ops.all (copyOK ti))))
    (fun e => ivOps ti tc ((c.wd (fwd e)).getD []))

end IntoVariant

/-! ### `bulk_chunked`, `associate` -/

section Bulk

variable (exn : T) (f : Fn T)

/-- The arguments `f` is called with: the two bounds, then the values as
lvalues. `shape` is the type of the bounds. -/
def bulkArgs (shape : T) (o : Op T) : List (T × Bool) :=
  (shape, false) :: (shape, false) :: o.args.map fun q => (q.base, true)

/-- `impls-for<bulk_chunked_t>::complete` on one child completion: the value
is forwarded as it came, and an exception from `f` is an error. -/
def bulkOp (shape : T) (o : Op T) : List (Op T) :=
  if o.tag = .value then
    match f.call (bulkArgs shape o) with
    | some (_, nt) => o :: (if nt then [] else [exnOp exn])
    | none => []
  else [o]

/-- Its `check-types`, as #384 proposes: `f` is callable with two bounds and
the values. -/
def bulkOK (shape : T) (o : Op T) : Bool :=
  !decide (o.tag = .value) || (f.call (bulkArgs shape o)).isSome

variable (env0 : E) (fwd : E → E)

/-- `bulk_chunked(c, policy, shape, f)`. -/
def St.bulkChunked (shape : T) (c : St E T) : St E T :=
  .basic env0
    (fun e? => chk (c.ask (e?.map fwd))
      (fun ops => .ofBool (ops.all (bulkOK f shape))))
    (fun e => ((c.wd (fwd e)).getD []).flatMap (bulkOp exn f shape))

/-- `bulk(c, policy, shape, f)`: lowered to `bulk_chunked` whatever the
environment. `bulk` has no `check-types` of its own. -/
def St.bulk (shape : T) (c : St E T) : St E T :=
  .lowered env0 (defaultCheck0 [c])
    (fun _ => some (St.bulkChunked exn f env0 fwd shape c))

/-- `associate(c, token)`: the child's completions, or stopped if the
association fails. -/
def St.associate (c : St E T) : St E T :=
  .basic env0 (fun e? => chk (c.ask (e?.map fwd)) (fun _ => .ok))
    (fun e => (c.wd (fwd e)).getD [] ++ [.stopped])

end Bulk

/-! ### `starts_on`, `on`, `affine`, `stopped_as_error` -/

section Lowered

variable (ti : TyInfo T) (env0 : E) (fwd j : E → E)

/-- `starts_on(sch, c)`: `let_value(continues_on(just(), sch), [c] { return
c; })`. `sch` is the schedule-sender, `j e` the environment of `c`, and
`nt` whether moving `c` and connecting it are `noexcept`. -/
def St.startsOn (sch c : St E T) (nt : Bool) : St E T :=
  .lowered env0 (defaultCheck0 [c])
    (fun _ => some (St.let_ ti .value ⟨fun _ => .sender c nt⟩ env0 fwd j
      (St.continuesOn ti env0 fwd sch (St.just env0 []))))

/-- `on(sch, c)`: `continues_on(starts_on(sch, c), orig_sch)`. `startSch e`
is the schedule-sender of `get_start_scheduler(e)`, `none` if `e` has no
start scheduler: the lowering is then over *`not-a-scheduler`*. -/
def St.on (startSch : E → Option (St E T)) (sch c : St E T) (nt : Bool) :
    St E T :=
  .lowered env0 (defaultCheck0 [c])
    (fun e => (startSch e).map fun orig =>
      St.continuesOn ti env0 fwd orig (St.startsOn ti env0 fwd j sch c nt))

/-- `affine(c)`: `continues_on(c, UNSTOPPABLE-SCHEDULER(
get_start_scheduler(e)))`. `unst` gives a schedule-sender its unstoppable
environment. Without a start scheduler the lowering is ill-formed. -/
def St.affine (startSch : E → Option (St E T)) (unst : E → E) (c : St E T) :
    St E T :=
  .lowered env0 (defaultCheck0 [c])
    (fun e => (startSch e).map fun s =>
      St.continuesOn ti env0 fwd (St.writeEnv env0 unst s) c)

/-- `stopped_as_error(c, err)`: `let_stopped(c, [err] { return
just_error(err); })`. -/
def St.stoppedAsError (err : T) (c : St E T) : St E T :=
  .lowered env0 (defaultCheck0 [c])
    (fun _ => some (St.let_ ti .stopped
      ⟨fun _ => .sender (St.justError env0 err) true⟩ env0 fwd j c))

end Lowered

/-! ### `stopped_as_optional`, `sync_wait` -/

section Single

variable [DecidableEq T] (ti : TyInfo T) (tc : TyCon T)

/-- `single-sender-value-type`. -/
inductive SV (T : Type) where
  | ill
  | void
  | ty (t : T)

/-- The value signatures, one for each class of matching operations. -/
def valueSigs (ops : List (Op T)) : List (Op T) :=
  dedup ((valueOps ops).map Op.norm)

def singleValue (ops : List (Op T)) : SV T :=
  match valueSigs ops with
  | [] => .void
  | [o] =>
    (match o.args with
    | [] => .void
    | [q] => .ty q.base
    | qs => .ty (tc.tuple (qs.map (·.base))))
  | _ => .ill

/-- `[](Ts&&... ts) noexcept(...) { return optional<V>(in_place, ts...); }`.
It is not constrained, so it is invocable with anything. -/
def optFn (v : T) : Fn T where
  call := fun _ => some (some ⟨tc.optional v, .val⟩, true)

variable (env0 : E) (fwd j : E → E)

/-- The `check-types` of `stopped_as_optional`, which is evaluated only
without an environment: the default one, and the child has a single value
type that is not `void`. -/
def saoCheck0 (c : St E T) : Check :=
  (defaultCheck0 [c]).and
    (match singleValue tc c.ndOps with
    | .ty _ => .ok
    | _ => .fails)

/-- `stopped_as_optional(c)`: `let_stopped(then(c, f), [] { return
just(optional<V>()); })`, with `V` the child's value type in the
environment. There is no lowering if the child has no single value type
there. -/
def St.stoppedAsOptional (c : St E T) : St E T :=
  .lowered env0 (saoCheck0 tc c)
    (fun e =>
      match c.wd (fwd e) with
      | none => none
      | some ops =>
        (match singleValue tc ops with
        | .ty v =>
          some (St.let_ ti .stopped
            ⟨fun _ => .sender (St.just env0 [tc.optional v]) true⟩ env0 fwd j
            (St.then ti.exn .value (optFn tc v) env0 fwd c))
        | _ => none))

/-- What `sync_wait` asks: `sync-wait-result-type` is well-formed, so there
is exactly one value signature. -/
def syncWaitOK (ops : List (Op T)) : Bool := (valueSigs ops).length == 1

/-- The same count with one template argument for each function type. -/
def syncWaitLiteral (ops : List (Op T)) : Bool :=
  (dedup (valueOps ops)).length == 1

end Single

/-! ### Examples

Environments are `Bool`: whether there is a start scheduler. `env<>` has
none. -/

/-- The types of the examples. -/
inductive Ty2 where
  | int
  | exn
  | shape
  | optInt
  | varInt
  | other
  | noCopy
  deriving DecidableEq

def exTi2 : TyInfo Ty2 :=
  ⟨.exn, fun q => q.1 != .noCopy, fun _ => true⟩

def exTc : TyCon Ty2 where
  optional
    | .int => .optInt
    | _ => .other
  tuple := fun _ => .other
  variant
    | [[.int]] => .varInt
    | _ => .other

/-- A schedule-sender that can fail with `exception_ptr` and stop. -/
def exSched : St Bool Ty2 :=
  .basic false (fun _ => .ok)
    (fun _ => [.value [], .error ⟨.exn, .rref⟩, .stopped])

/-- `get_start_scheduler(env)`, where there is one. -/
def exStart : Bool → Option (St Bool Ty2)
  | true => some exSched
  | false => none

/-- `on(sch, just(0))`. -/
def exOn2 : St Bool Ty2 :=
  St.on exTi2 false id id exStart exSched (St.just false [.int]) true

/-- **As drafted it is not a dependent sender and has no signatures without
an environment** (#398), now from the lowering itself. -/
theorem exOn_nd2 : exOn2.nd = .ill := rfl

theorem exOn_wd2 :
    exOn2.wd true =
      some [.value [⟨.int, .rref⟩], .error ⟨.exn, .rref⟩, .stopped,
        .error ⟨.exn, .rref⟩, .stopped] := by
  decide

/-- `affine(just(0))`. -/
def exAffine : St Bool Ty2 :=
  St.affine exTi2 false id exStart id (St.just false [.int])

/-- **`affine` has the same problem.** -/
theorem exAffine_nd : exAffine.nd = .ill := rfl

theorem exAffine_wd :
    exAffine.wd true =
      some [.value [⟨.int, .rref⟩], .error ⟨.exn, .rref⟩, .stopped] := by
  decide

/-- `starts_on(sch, just(0))`. -/
def exStartsOn : St Bool Ty2 :=
  St.startsOn exTi2 false id id exSched (St.just false [.int]) true

/-- It lowers without reading the environment, so it has signatures without
one, the same as with one. -/
theorem exStartsOn_nd :
    exStartsOn.nd =
      .sigs [.value [⟨.int, .rref⟩], .error ⟨.exn, .rref⟩, .stopped] :=
  rfl

theorem exStartsOn_wd (e : Bool) :
    exStartsOn.wd e =
      some [.value [⟨.int, .rref⟩], .error ⟨.exn, .rref⟩, .stopped] := by
  cases e <;> decide

/-- `read_env(get_start_scheduler)`, with the scheduler's type as `int`: it
is answered in every environment here, as it is under `starts_on`. -/
def exReadStart : St Bool Ty2 :=
  St.readEnv false .exn (fun _ => some (⟨.int, .val⟩, true))

/-- `starts_on(sch, read_env(get_start_scheduler))` is reported as dependent,
though its signatures are the same in every environment. -/
theorem exStartsOn_dep :
    (St.startsOn exTi2 false id id exSched exReadStart true).nd
      = .dependent ∧
    ∀ e, (St.startsOn exTi2 false id id exSched exReadStart true).wd e =
      some [.value [⟨.int, .val⟩], .error ⟨.exn, .rref⟩, .stopped] := by
  refine ⟨rfl, ?_⟩
  intro e
  cases e <;> decide

/-- A sender that sends an `int` or stops. -/
def exIntOrStop : St Bool Ty2 :=
  .basic false (fun _ => .ok) (fun _ => [.value [⟨.int, .rref⟩], .stopped])

/-- `stopped_as_optional(exIntOrStop)`. -/
def exSAO : St Bool Ty2 :=
  St.stoppedAsOptional exTi2 exTc false id id exIntOrStop

/-- Its value completion is evaluated in two places, with a prvalue and with
an xvalue. -/
theorem exSAO_ops :
    exSAO.wd true =
      some [.value [⟨.optInt, .val⟩], .value [⟨.optInt, .rref⟩]] := by
  decide

/-- **That is one signature**, since the two match. -/
theorem exSAO_one :
    valueSigs ((exSAO.wd true).getD []) = [.value [⟨.optInt, .rref⟩]] := by
  decide

theorem exSAO_syncWait : syncWaitOK ((exSAO.wd true).getD []) = true := by
  decide

/-- With one template argument for each function type, `sync_wait` would
reject it. -/
theorem exSAO_literal :
    syncWaitLiteral ((exSAO.wd true).getD []) = false := by
  decide

/-- `when_all(just(0), just_error(0))`, by the rule for the value
completion. -/
def exWA2 (valueRule : List (List (Op Ty2)) → List (Op Ty2)) :
    St Bool Ty2 :=
  St.whenAll exTi2 false id valueRule
    [St.just false [.int], St.justError false .int]

/-- **As drafted `sync_wait` accepts it**: the spurious `set_value_t()` is
its one value signature. -/
theorem exWA_syncWait_draft :
    syncWaitOK (((exWA2 waValueDraft).wd true).getD []) = true := by
  decide

theorem exWA_syncWait_fix :
    syncWaitOK (((exWA2 waValueFix).wd true).getD []) = false := by
  decide

/-- A sender that sends an `int`, or fails with an lvalue of a type that
cannot be copied. -/
def exNoCopyErr : St Bool Ty2 :=
  .basic false (fun _ => .ok)
    (fun _ => [.value [⟨.int, .rref⟩], .error ⟨.noCopy, .lref⟩])

/-- **`into_variant` rejects it**, though it would only forward the
error. -/
theorem exIV_error :
    (St.intoVariant exTi2 exTc false id exNoCopyErr).wd true = none := by
  decide

/-- Over a sender that sends an `int` or stops, it sends the variant. -/
theorem exIV_ops :
    (St.intoVariant exTi2 exTc false id exIntOrStop).wd true =
      some [.value [⟨.varInt, .val⟩], .stopped] := by
  decide

/-- `[](Shape, Shape, int&) noexcept {}`. -/
def exBulkF : Fn Ty2 where
  call
    | [(.shape, _), (.shape, _), (.int, true)] => some (none, true)
    | _ => none

/-- `bulk(just(0), policy, shape, exBulkF)` lowers the same way in every
environment, so it has signatures without one. -/
theorem exBulk_nd :
    (St.bulk .exn exBulkF false id .shape (St.just false [.int])).nd =
      .sigs [.value [⟨.int, .rref⟩]] :=
  rfl

/-- With a function that cannot be called it has none, by way of the lowered
sender. -/
theorem exBulk_bad :
    (St.bulk Ty2.exn ⟨fun _ => none⟩ false id Ty2.shape
      (St.just false [Ty2.int])).nd = .ill :=
  rfl

end CS
end StdExec
