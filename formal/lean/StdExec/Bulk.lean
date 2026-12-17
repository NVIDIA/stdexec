/-
Copyright (c) 2026 NVIDIA Corporation
Licensed under the Apache License Version 2.0 with LLVM Exceptions
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

  https://llvm.org/LICENSE.txt

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/
import StdExec.WhenAll

/-!
# `bulk` over a scheduler whose domain customizes it
(`[exec.bulk]`, `[exec.par.scheduler]`/8-12, `[exec.snd.transform]`)

`bulk` is the one algorithm for which the standard itself has a
customization: *`parallel-scheduler-domain`* replaces `bulk_chunked` and
`bulk_unchunked` senders with ones that hand the iterations to the parallel
scheduler's backend. This module follows a `bulk` sender through
`transform_sender` and asks when that replacement is chosen, and what it
needs once chosen.

## The model

* `Algo.bulk`: *`bulk-algo`*`(c, policy, shape, f)` with no customization.
  `f` is called where `c` completes with a value, so it is `then` as far as
  sites and attributes go.
* `bulkSpec`: `transform_sender` for three sender types over one child:
  `bulk`, `bulk_chunked`, and the sender the domain `parTag` replaces
  `bulk_chunked` with. `bulk.transform_sender` lowers `bulk` to
  `bulk_chunked` (`[exec.bulk]`/4). All three have their child's `set_value`
  completion domain.
* `Beh.parBulk p c s`: the replacement, calling the backend of scheduler
  `s`. When `c` completes with a value, the receiver is completed from
  `s`'s resource; `c`'s other completions are forwarded. It advertises what
  `c` does.

## Results

* `bulk_transforms`: **the replacement is chosen exactly when the child's
  `set_value` completion domain is `parTag` itself.** It takes two steps of
  *`transform-recurse`*: `bulk` to `bulk_chunked`, then `bulk_chunked` to the
  replacement, with the completion domain read again in between.
* `Algo.bulk_keyOK`: if what the child advertises is true, the domain that
  is dispatched on covers where `f` would have been called.
* `Beh.parBulk_okAt_of_sched`: if the child has a `set_value` completion
  scheduler and the replacement uses that scheduler's backend, what the
  replacement advertises is true.
* `ex1_other_backend`: with the backend of another scheduler of the same
  domain, it is false: the sender advertises one scheduler and completes on
  the other's resource.

`[exec.par.scheduler]`/11-12 call the backend `b`, defined in /7 as the
backend of "`sch`". *`parallel-scheduler-domain`* has no state, so its
`transform_sender` has only the sender and the environment to find a
scheduler in. The examples show when there is one to find. Two parallel
schedulers `p1` and `p2` with different backends, and another scheduler `o`
in `default_domain`:

* `ex1_*`: `schedule(p1) | bulk(...)`. Chosen; the completion scheduler is
  `p1`.
* `exWA_*`: `when_all(schedule(p1), schedule(p2)) | bulk(...)`. **Chosen,
  and there is no completion scheduler.** Either backend keeps what the
  sender advertises true (`exWA_any_backend`), so the domain does not say
  which.
* `exIdiom_*`: `starts_on(p1, just() | bulk(...))`. The inner sender is
  connected with `SCHED-ENV(p1)`, and `just()` reports the scheduler it is
  started on (`[exec.snd.general]`/4). Chosen, with `p1`.
* `exNested_not_selected`: `starts_on(p1, starts_on(o, just() | bulk(...)))`.
  The inner sender is connected with `SCHED-ENV(o)`, which names `o`'s own
  domain. Not chosen: the `bulk` runs on `o`.

## Baseline

The draft is read with the resolutions proposed in these issues of
cplusplus/sender-receiver: #365 (*`inline-attrs`* and `get_domain` go
through `get_start_scheduler`), #378 (`let-env` hides the outer start
scheduler and domain) and #379 (a scheduler's domain is its `set_value`
completion domain, in `[exec.par.scheduler]`/8 and in `SCHED-ENV`). With
#365, `schedule(inline_scheduler())` is the same sender as `just()` here.

## Not modeled

`bulk_unchunked`, which is dispatched like `bulk_chunked`. `f` throwing, and
the backend failing or stopping: the replacement here only forwards `c`'s
errors and stopped completions. The policy. A domain derived from
*`parallel-scheduler-domain`*.
-/

namespace StdExec

namespace TransformSpec

variable {S D E : Type} [DecidableEq D] {w : TransformSpec S D E}

/-- `Recurse.next`, with the step named. -/
theorem Recurse.next' {p : Pass} {e : E} {s s' r : S}
    (hs : w.step p s e = s') (hne : s' ≠ s) (hr : w.Recurse p e s' r) :
    w.Recurse p e s r := by
  subst hs
  exact .next hne hr

end TransformSpec

/-! ### `bulk` and its dispatch -/

/-- The sender types `transform_sender` sees: `bulk(c, ...)`,
`bulk_chunked(c, ...)`, and the sender a domain replaces `bulk_chunked`
with. -/
inductive BulkS where
  | bulk
  | chunked
  | par
  deriving DecidableEq

section Bulk

variable {Sch R D : Type}

/-- *`bulk-algo`*`(c, policy, shape, f)`, uncustomized: `f` is called where
`c` completes with a value (`[exec.bulk]`/5, /7). `thr`: `f` can throw. -/
def Algo.bulk [DecidableEq D] (ct : D → D → Option D) (thr : Bool)
    (c : Beh Sch R D) : Algo Sch R D :=
  Algo.then_ ct thr c

/-- **The domain a `bulk` sender is dispatched on covers where `f` would
have been called**, if what its child advertises is true. -/
theorem Algo.bulk_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (okc : c.OKAt p ct e x₀) :
    (Algo.bulk ct thr c).KeyOK p ct e x₀ :=
  Algo.then_keyOK thr okc

variable [DecidableEq D]

/-- `transform_sender` for the three sender types over a child `c`. The
domain `parTag` replaces `bulk_chunked` (`[exec.par.scheduler]`/8, /11);
`bulk.transform_sender` lowers `bulk` to `bulk_chunked` (`[exec.bulk]`/4).
`deflt` is `default_domain`. -/
def bulkSpec (p : Places Sch R D) (ct : D → D → Option D) (thr : Bool)
    (dfl : Option D) (deflt parTag : D) (c : Beh Sch R D) :
    TransformSpec BulkS D (StartEnv Sch D) :=
  dispatchSpec p dfl deflt (fun _ => Algo.bulk ct thr c)
    (fun d pass s _ =>
      match pass, s with
      | .setValue, .chunked => if d = parTag then some .par else none
      | _, _ => none)
    (fun pass s _ =>
      match pass, s with
      | .setValue, .bulk => some .chunked
      | _, _ => none)

variable {p : Places Sch R D} {ct : D → D → Option D} {thr : Bool}
  {dfl : Option D} {deflt parTag : D} {c : Beh Sch R D}

/-- `bulk` is lowered to `bulk_chunked` whatever its completion domain. -/
theorem bulkSpec_step_bulk (e : StartEnv Sch D) :
    (bulkSpec p ct thr dfl deflt parTag c).step .setValue .bulk e
      = .chunked := by
  unfold TransformSpec.step TransformSpec.transformed
  split
  · split <;> rfl
  · rfl

/-- The replacement is not transformed again. -/
theorem bulkSpec_step_par (e : StartEnv Sch D) :
    (bulkSpec p ct thr dfl deflt parTag c).step .setValue .par e = .par := by
  unfold TransformSpec.step TransformSpec.transformed
  split
  · split <;> rfl
  · rfl

/-- The start pass changes nothing. -/
theorem bulkSpec_step_start (s : BulkS) (e : StartEnv Sch D) :
    (bulkSpec p ct thr dfl deflt parTag c).step .start s e = s := by
  unfold TransformSpec.step TransformSpec.transformed
  split
  · split <;> rfl
  · rfl

/-- `bulk_chunked` is replaced when its completion domain is `parTag`. -/
theorem bulkSpec_step_chunked (hne : parTag ≠ deflt) (e : StartEnv Sch D) :
    (bulkSpec p ct thr dfl deflt parTag c).step .setValue .chunked e =
      if c.dom e .value = some (.tag parTag) then .par else .chunked := by
  have hcd : (bulkSpec p ct thr dfl deflt parTag c).completionDomain
      .chunked e = (c.dom e .value).getD (.tag deflt) := rfl
  simp only [TransformSpec.step, TransformSpec.domOf, hcd]
  cases hd : c.dom e .value with
  | none =>
    simp [TransformSpec.transformed, TransformSpec.default, bulkSpec,
      dispatchSpec]
  | some d =>
    cases d with
    | tag d =>
      by_cases h : d = parTag
      · subst h
        simp [TransformSpec.transformed, TransformSpec.default, bulkSpec,
          dispatchSpec, hne]
      · simp [TransformSpec.transformed, TransformSpec.default, bulkSpec,
          dispatchSpec, h]
    | indet ds =>
      simp [TransformSpec.transformed, TransformSpec.default, bulkSpec,
        dispatchSpec]

/-- **`transform_sender` replaces a `bulk` sender exactly when its child's
`set_value` completion domain is `parTag`.** Otherwise the result is
`bulk_chunked`. -/
theorem bulk_transforms (hne : parTag ≠ deflt) (e : StartEnv Sch D) :
    (bulkSpec p ct thr dfl deflt parTag c).Transforms e .bulk
      (if c.dom e .value = some (.tag parTag) then .par else .chunked) := by
  have hch := bulkSpec_step_chunked (p := p) (ct := ct) (thr := thr)
    (dfl := dfl) (c := c) hne e
  by_cases h : c.dom e .value = some (.tag parTag)
  · simp only [h, ite_true] at hch ⊢
    refine ⟨.par, ?_, .stop (bulkSpec_step_start _ e)⟩
    refine .next' (bulkSpec_step_bulk e) (by decide) ?_
    exact .next' hch (by decide) (.stop (bulkSpec_step_par e))
  · simp only [h, ite_false] at hch ⊢
    refine ⟨.chunked, ?_, .stop (bulkSpec_step_start _ e)⟩
    exact .next' (bulkSpec_step_bulk e) (by decide) (.stop hch)

theorem bulk_selected (hne : parTag ≠ deflt) {e : StartEnv Sch D}
    (h : c.dom e .value = some (.tag parTag)) :
    (bulkSpec p ct thr dfl deflt parTag c).Transforms e .bulk .par := by
  have := bulk_transforms (p := p) (ct := ct) (thr := thr) (dfl := dfl)
    (c := c) hne e
  simpa only [h, ite_true] using this

theorem bulk_not_selected (hne : parTag ≠ deflt) {e : StartEnv Sch D}
    (h : c.dom e .value ≠ some (.tag parTag)) :
    (bulkSpec p ct thr dfl deflt parTag c).Transforms e .bulk .chunked := by
  have := bulk_transforms (p := p) (ct := ct) (thr := thr) (dfl := dfl)
    (c := c) hne e
  simpa only [h, ite_false] using this

/-! ### The replacement -/

/-- The sender *`parallel-scheduler-domain`* replaces `bulk_chunked(c, ...)`
with (`[exec.par.scheduler]`/11), calling the backend of `s`. When `c`
completes with a value the iterations are handed to the backend, and the
receiver is completed from `s`'s resource. `c`'s other completions are
forwarded. It advertises what `c` does. -/
def Beh.parBulk (p : Places Sch R D) (c : Beh Sch R D) (s : Sch) :
    Beh Sch R D where
  has e := c.has e
  sites e x₀ t x :=
    match t with
    | .value => (∃ y, c.sites e x₀ .value y) ∧ x = .on (p.resource s)
    | .error => c.sites e x₀ .error x
    | .stopped => c.sites e x₀ .stopped x
  sched e := c.sched e
  dom e := c.dom e

omit [DecidableEq D] in
theorem Beh.parBulk_hasIff (p : Places Sch R D) {c : Beh Sch R D}
    (hc : c.HasIff) (s : Sch) : (Beh.parBulk p c s).HasIff := by
  intro e x₀ t
  cases t with
  | value =>
    exact ⟨fun h => ⟨_, (hc e x₀ .value).1 h, rfl⟩,
      fun ⟨_, h, _⟩ => (hc e x₀ .value).2 h⟩
  | error => exact hc e x₀ .error
  | stopped => exact hc e x₀ .stopped

omit [DecidableEq D] in
/-- What the replacement advertises is true if the backend's resource is
the one the child's completion scheduler names, when it names one, and is in
a domain the child's completion domain covers. -/
theorem Beh.parBulk_okAt {c : Beh Sch R D} {s : Sch} {e : StartEnv Sch D}
    {x₀ : Site R} (ok : c.OKAt p ct e x₀)
    (hs : ∀ s', c.sched e .value = some s' → p.resource s' = p.resource s)
    (hd : ∀ d, c.dom e .value = some d → (∃ y, c.sites e x₀ .value y) →
      d.Covers ct (p.dom s)) :
    (Beh.parBulk p c s).OKAt p ct e x₀ := by
  refine ⟨fun t s' hk => ⟨(ok.1 t s' hk).1, fun x hx => ?_⟩,
    fun t d hk => ⟨(ok.2 t d hk).1, fun x hx => ?_⟩⟩
  · cases t with
    | value => rw [hs s' hk]; exact hx.2
    | error => exact (ok.1 .error s' hk).2 x hx
    | stopped => exact (ok.1 .stopped s' hk).2 x hx
  · cases t with
    | value => exact ⟨_, hx.2, hd d hk hx.1⟩
    | error => exact (ok.2 .error d hk).2 x hx
    | stopped => exact (ok.2 .stopped d hk).2 x hx

omit [DecidableEq D] in
/-- **With the backend of the child's `set_value` completion scheduler, what
the replacement advertises is true.** -/
theorem Beh.parBulk_okAt_of_sched {c : Beh Sch R D} {s : Sch}
    {e : StartEnv Sch D} {x₀ : Site R} (ok : c.OKAt p ct e x₀)
    (hs : c.sched e .value = some s) :
    (Beh.parBulk p c s).OKAt p ct e x₀ := by
  refine Beh.parBulk_okAt ok (fun s' h => ?_) fun d hd ⟨y, hy⟩ => ?_
  · rw [hs] at h
    cases h
    rfl
  · have hy' := (ok.1 .value s hs).2 y hy
    obtain ⟨r, hr, hc⟩ := (ok.2 .value d hd).2 y hy
    rw [hy'] at hr
    cases hr
    exact hc

end Bulk

/-! ### Examples

Two parallel schedulers with different backends, `p1` and `p2`, and another
scheduler `o`. A scheduler is its own resource. The domains are
*`parallel-scheduler-domain`* (`true`) and `default_domain` (`false`). -/

inductive PSch where
  | p1
  | p2
  | o
  deriving DecidableEq

def parPlaces : Places PSch PSch Bool where
  resource := id
  domainOf r :=
    match r with
    | .o => false
    | _ => true
  fails := fun _ => false
  stops := fun _ => false

/-- `transform_sender` for `bulk` over a child. -/
def exSpec (c : Beh PSch PSch Bool) :
    TransformSpec BulkS Bool (StartEnv PSch Bool) :=
  bulkSpec parPlaces discreteCt false none false true c

/-- A receiver whose start scheduler is `o`. -/
def exEnv : StartEnv PSch Bool := .ofSched .o

theorem exEnv_trueAt :
    exEnv.TrueAt parPlaces discreteCt none (.on .o) :=
  StartEnv.trueAt_ofSched parPlaces discreteCt none .o

/-! #### `schedule(p1) | bulk(...)` -/

/-- `schedule(p1)`. -/
def ex1 : Beh PSch PSch Bool := Beh.schedule parPlaces .p1

/-- The replacement is chosen. -/
theorem ex1_selected (e : StartEnv PSch Bool) :
    (exSpec ex1).Transforms e .bulk .par :=
  bulk_selected (by decide) rfl

/-- Its completion scheduler is `p1`. -/
theorem ex1_sched (e : StartEnv PSch Bool) : ex1.sched e .value = some .p1 :=
  rfl

/-- With `p1`'s backend, what the replacement advertises is true. -/
theorem ex1_okAt :
    (Beh.parBulk parPlaces ex1 .p1).OKAt parPlaces discreteCt exEnv
      (.on .o) :=
  Beh.parBulk_okAt_of_sched
    ((Beh.schedule_sound parPlaces discreteCt none .p1).2 _ _ exEnv_trueAt)
    rfl

/-- **With `p2`'s backend it is false**: the sender advertises `p1` and
completes on `p2`'s resource. -/
theorem ex1_other_backend :
    ¬ (Beh.parBulk parPlaces ex1 .p2).OKAt parPlaces discreteCt exEnv
      (.on .o) := by
  intro ok
  have := (ok.1 .value .p1 rfl).2 (.on .p2)
    ⟨⟨.on .p1, .inl ⟨rfl, rfl⟩⟩, rfl⟩
  cases this

/-! #### `when_all(schedule(p1), schedule(p2)) | bulk(...)` -/

/-- `when_all(schedule(p1), schedule(p2))`. -/
def exWA : Beh PSch PSch Bool :=
  Beh.whenAll discreteCt feeds false
    [Beh.schedule parPlaces .p1, Beh.schedule parPlaces .p2]

/-- Its `set_value` completion domain is the parallel scheduler's. -/
theorem exWA_dom (e : StartEnv PSch Bool) :
    exWA.dom e .value = some (.tag true) :=
  rfl

/-- So the replacement is chosen. -/
theorem exWA_selected (e : StartEnv PSch Bool) :
    (exSpec exWA).Transforms e .bulk .par :=
  bulk_selected (by decide) (exWA_dom e)

/-- **And it has no completion scheduler.** -/
theorem exWA_no_sched (e : StartEnv PSch Bool) :
    exWA.sched e .value = none :=
  rfl

theorem exWA_okAt : exWA.OKAt parPlaces discreteCt exEnv (.on .o) := by
  refine Beh.whenAll_okAt false (fun c hm => ?_) fun c hm => ?_
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl
    · exact (Beh.schedule_sound parPlaces discreteCt none .p1).1
    · exact (Beh.schedule_sound parPlaces discreteCt none .p2).1
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl
    · exact (Beh.schedule_sound parPlaces discreteCt none .p1).2 _ _
        exEnv_trueAt
    · exact (Beh.schedule_sound parPlaces discreteCt none .p2).2 _ _
        exEnv_trueAt

/-- Either parallel scheduler's backend keeps what the sender advertises
true, so the completion domain does not say which to use. -/
theorem exWA_any_backend (s : PSch) (hs : s ≠ .o) :
    (Beh.parBulk parPlaces exWA s).OKAt parPlaces discreteCt exEnv
      (.on .o) := by
  refine Beh.parBulk_okAt exWA_okAt (fun s' h => ?_) fun d hd _ => ?_
  · rw [exWA_no_sched] at h
    cases h
  · rw [exWA_dom] at hd
    cases hd
    cases s with
    | p1 => exact Dom.Covers.tag_self _ _
    | p2 => exact Dom.Covers.tag_self _ _
    | o => exact absurd rfl hs

/-! #### `starts_on(p1, just() | bulk(...))` -/

/-- `just()`. Nothing in `[exec.just]` gives it attributes, so
`[exec.snd.general]`/3-4 decide them: it reports the scheduler it is started
on, and the domain of the agent that starts it. `Beh.just` reads both from
its environment. -/
def exJust : Beh PSch PSch Bool := Beh.just parPlaces none .value

/-- `starts_on(p1, ...)` connects its child with `SCHED-ENV(p1)`. The
replacement is chosen. -/
theorem exIdiom_selected :
    (exSpec exJust).Transforms (.ofSched .p1) .bulk .par :=
  bulk_selected (by decide) rfl

/-- The completion scheduler is `p1`. -/
theorem exIdiom_sched : exJust.sched (.ofSched .p1) .value = some .p1 :=
  rfl

/-! #### `starts_on(p1, starts_on(o, just() | bulk(...)))` -/

/-- The innermost sender is connected with `SCHED-ENV(o)`, whose domain is
`o`'s. The `bulk` runs on `o`, and the replacement is not chosen. -/
theorem exNested_not_selected :
    (exSpec exJust).Transforms (.ofSched .o) .bulk .chunked :=
  bulk_not_selected (by decide) (by decide)

end StdExec
