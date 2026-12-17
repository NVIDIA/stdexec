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
import StdExec.Dispatch

/-!
# `on`

`[exec.on]` has two forms. Both are specified twice: by what
`on.transform_sender(set_value, out_sndr, env)` returns (paragraph 6), and by
what starting the operation shall do (paragraphs 7 and 8). This module takes
the first as the definition and checks the second against it.

* `on(sch, sndr)` is `continues_on(starts_on(sch, sndr), orig)`, where `orig`
  is `get_start_scheduler(env)`.
* `on(sndr, sch, closure)` is
  `continues_on(closure(continues_on(sndr, sch)), orig)`, where `orig` is
  `get_completion_scheduler<set_value_t>(get_env(sndr), env)`.

In both, the sender is ill-formed if `orig` is: *`call-with-default`* then
gives *`not-a-scheduler`*. `Beh.withSched` models that as a sender with no
completions.

## What is proved

* `Beh.on1_sound`, `Beh.on2_sound`: what `on` advertises is true, whatever its
  child, its closure and its environment. Its completion schedulers and
  domains are those of the last `continues_on`.
* `Beh.on1_returns`: **`on(sch, sndr)` comes back to where it was started, if
  its environment is true.** Every completion is on the site the operation was
  started on, or, if scheduling onto `orig` can fail, on an agent that
  nothing names.
* `exOnIn_illformed`: `on` needs a start scheduler to return to. Inside
  `let_error(pred, f)` where `pred` has no error completion scheduler, the
  sender `f` returns is given none, so `on(o, just())` there is ill-formed.
* `Beh.on2_returns`: `on(sndr, sch, closure)` comes back to where `sndr`
  completes with a value. `exOn2_error`: when `sndr` completes with an error
  somewhere else, the error is still delivered where `sndr` completes with a
  value.
* `Algo.on1_keyOK`, `Algo.on2_keyOK`: the set-value pass looks for a
  customization of either form in `sch`'s domain, where the work is done.
  `Algo.on1_key_eq_startsOn`: that is also where `starts_on(sch, sndr)`, the
  inner sender of what `on(sch, sndr)` is replaced with, is looked up.
  `exOn1_*`, `exOn2_*`: the value completion domain is `orig`'s, which can
  be unrelated.

## Baseline

The draft is read with the resolutions proposed in these issues of
cplusplus/sender-receiver, besides those `Dispatch.lean` assumes:

* #355, and the comment on it for the second form: both forms answer
  `get_completion_domain<>` with `sch`'s `set_value` completion domain.
* #382: `[exec.on]`/1 and /8 say the second form returns to `sndr`'s
  `set_value` completion scheduler.

## Not modeled

The closure of the second form is any function from senders to senders;
nothing is assumed about it. Scheduling failures are on an agent that
nothing names, as in `Where.lean`.
-/

namespace StdExec

section WithSched

variable {Sch R D : Type}

/-- A sender with no completions that advertises nothing. -/
def Beh.nothing : Beh Sch R D where
  has _ _ := false
  sites _ _ _ _ := False
  sched _ _ := none
  dom _ _ := none

/-- The sender `f s`, where `s` is a scheduler read from the environment, or
the sender with no completions if there is none. -/
def Beh.pick (o : StartEnv Sch D → Option Sch) (f : Sch → Beh Sch R D)
    (e : StartEnv Sch D) : Beh Sch R D :=
  match o e with
  | some s => f s
  | none => .nothing

/-- A sender whose definition uses a scheduler that it reads from the
environment of the receiver it is connected to. It is ill-formed, which is
modeled as having no completions, if there is no such scheduler. -/
def Beh.withSched (o : StartEnv Sch D → Option Sch) (f : Sch → Beh Sch R D) :
    Beh Sch R D where
  has e := (Beh.pick o f e).has e
  sites e := (Beh.pick o f e).sites e
  sched e := (Beh.pick o f e).sched e
  dom e := (Beh.pick o f e).dom e

theorem Beh.withSched_hasIff {o : StartEnv Sch D → Option Sch}
    {f : Sch → Beh Sch R D} (h : ∀ s, (f s).HasIff) :
    (Beh.withSched o f).HasIff := by
  intro e x₀ t
  show (Beh.pick o f e).has e t = true ↔ ∃ x, (Beh.pick o f e).sites e x₀ t x
  rcases ho : o e with _ | s
  · simp [Beh.pick, ho, Beh.nothing]
  · simp only [Beh.pick, ho]
    exact h s e x₀ t

theorem Beh.withSched_okAt {p : Places Sch R D} {ct : D → D → Option D}
    {o : StartEnv Sch D → Option Sch} {f : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R}
    (h : ∀ s, o e = some s → (f s).OKAt p ct e x₀) :
    (Beh.withSched o f).OKAt p ct e x₀ := by
  show (Beh.pick o f e).OKAt p ct e x₀
  rcases ho : o e with _ | s
  · simp only [Beh.pick, ho]
    exact ⟨fun _ _ hk => by simp [Beh.nothing] at hk,
      fun _ _ hk => by simp [Beh.nothing] at hk⟩
  · simp only [Beh.pick, ho]
    exact h s ho

theorem Beh.withSched_sites_of {o : StartEnv Sch D → Option Sch}
    {f : Sch → Beh Sch R D} {e : StartEnv Sch D} {s : Sch} (ho : o e = some s)
    {x₀ x : Site R} {t : Tag} (h : (f s).sites e x₀ t x) :
    (Beh.withSched o f).sites e x₀ t x := by
  show (Beh.pick o f e).sites e x₀ t x
  simp only [Beh.pick, ho]
  exact h

/-- **Where a sender that ends in `continues_on(…, orig)` completes**: on
`orig`'s resource, or, if scheduling onto `orig` can fail, on an agent that
nothing names. -/
theorem Beh.withSched_continuesOn_sites {p : Places Sch R D}
    {o : StartEnv Sch D → Option Sch} {g : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {x₀ x : Site R} {t : Tag}
    (h : (Beh.withSched o fun s => Beh.continuesOn p (g s) s).sites e x₀ t x) :
    ∃ s, o e = some s ∧
      (x = .on (p.resource s) ∨
        (x = .unspecified ∧ (p.fails s = true ∨ p.stops s = true))) := by
  change (Beh.pick o _ e).sites e x₀ t x at h
  rcases ho : o e with _ | s
  · simp [Beh.pick, ho, Beh.nothing] at h
  · simp only [Beh.pick, ho, Beh.continuesOn, atCO] at h
    refine ⟨s, rfl, ?_⟩
    rcases h with ⟨_, hx⟩ | ⟨_, hf, _, hx⟩ | ⟨_, hst, _, hx⟩
    · exact .inl hx
    · exact .inr ⟨hx, .inl hf⟩
    · exact .inr ⟨hx, .inr hst⟩

end WithSched

/-! ### `on(sch, sndr)` -/

section On1

variable {Sch R D : Type} [DecidableEq D]

/-- `on(sch, c)`: `continues_on(starts_on(sch, c), orig)`, where `orig` is
`get_start_scheduler(env)`. -/
def Beh.on1 (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
    (thr : Bool) (s : Sch) (c : Beh Sch R D) : Beh Sch R D :=
  Beh.withSched (·.start) fun o =>
    Beh.continuesOn p (Beh.startsOn p ct dfl thr s c) o

variable {p : Places Sch R D} {ct : D → D → Option D} {dfl : Option D}
  {thr : Bool} {s : Sch} {c : Beh Sch R D}

/-- **What `on(sch, c)` advertises is true**, whatever `c` and the
environment are. -/
theorem Beh.on1_sound : (Beh.on1 p ct dfl thr s c).Sound p ct dfl :=
  ⟨Beh.withSched_hasIff fun o => (Beh.continuesOn_sound p ct dfl _ o).1,
    fun e x₀ _ =>
      Beh.withSched_okAt fun o _ => Beh.continuesOn_okAt p ct _ o e x₀⟩

/-- **`on(sch, c)` comes back to where it was started, if its environment is
true.** Every completion is on the site the operation was started on, or, if
scheduling onto the start scheduler can fail, on an agent that nothing
names. -/
theorem Beh.on1_returns {e : StartEnv Sch D} {x₀ x : Site R} {t : Tag}
    (he : e.TrueAt p ct dfl x₀)
    (h : (Beh.on1 p ct dfl thr s c).sites e x₀ t x) :
    ∃ o, e.start = some o ∧
      (x = x₀ ∨ (x = .unspecified ∧ (p.fails o = true ∨ p.stops o = true)))
      := by
  obtain ⟨o, ho, hx⟩ := Beh.withSched_continuesOn_sites h
  refine ⟨o, ho, ?_⟩
  rw [he.1 o ho]
  exact hx

/-- **If the start scheduler can neither fail nor stop, it is the completion
scheduler of `on(sch, c)` for every tag `on(sch, c)` can complete with**,
whatever `sch` can do. A failure to reach `sch` is itself delivered on the
start scheduler. -/
theorem Beh.on1_sched {e : StartEnv Sch D} {o : Sch} {t : Tag}
    (ho : e.start = some o) (hf : p.fails o = false)
    (hs : p.stops o = false)
    (h : (Beh.on1 p ct dfl thr s c).has e t = true) :
    (Beh.on1 p ct dfl thr s c).sched e t = some o := by
  simp only [Beh.on1, Beh.withSched, Beh.pick, ho, Beh.continuesOn] at h ⊢
  generalize (Beh.startsOn p ct dfl thr s c).has e = g at h ⊢
  cases t <;> simp_all [hasCO, schedCO]

end On1

/-! ### `on(sndr, sch, closure)` -/

section On2

variable {Sch R D : Type}

/-- `on(c, sch, k)`: `continues_on(k(continues_on(c, sch)), orig)`, where
`orig` is `get_completion_scheduler<set_value_t>(get_env(c), env)`. -/
def Beh.on2 (p : Places Sch R D) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : Beh Sch R D :=
  Beh.withSched (fun e => c.sched e .value) fun o =>
    Beh.continuesOn p (k (Beh.continuesOn p c s)) o

variable {p : Places Sch R D} {ct : D → D → Option D} {c : Beh Sch R D}
  {s : Sch} {k : Beh Sch R D → Beh Sch R D}

/-- **What `on(c, sch, k)` advertises is true**, whatever `c`, `k` and the
environment are. -/
theorem Beh.on2_sound (dfl : Option D) : (Beh.on2 p c s k).Sound p ct dfl :=
  ⟨Beh.withSched_hasIff fun o => (Beh.continuesOn_sound p ct dfl _ o).1,
    fun e x₀ _ =>
      Beh.withSched_okAt fun o _ => Beh.continuesOn_okAt p ct _ o e x₀⟩

/-- **`on(c, sch, k)` comes back to where `c` completes with a value**, if
what `c` advertises is true. Every completion, with any tag, is on that site,
or, if scheduling onto `orig` can fail, on an agent that nothing names. -/
theorem Beh.on2_returns {e : StartEnv Sch D} {x₀ x y : Site R} {t : Tag}
    (okc : c.OKAt p ct e x₀) (hy : c.sites e x₀ .value y)
    (h : (Beh.on2 p c s k).sites e x₀ t x) :
    ∃ o, c.sched e .value = some o ∧
      (x = y ∨ (x = .unspecified ∧ (p.fails o = true ∨ p.stops o = true)))
      := by
  obtain ⟨o, ho, hx⟩ := Beh.withSched_continuesOn_sites h
  refine ⟨o, ho, ?_⟩
  rw [(okc.1 .value o ho).2 y hy]
  exact hx

end On2

/-! ### Dispatch -/

section Algo

variable {Sch R D : Type} [DecidableEq D]

/-- `on(sch, c)` for `transform_sender`: `c` is started on `sch`'s resource.
It answers `get_completion_domain<void>` with `sch`'s domain. -/
def Algo.on1 (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
    (thr : Bool) (s : Sch) (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.on1 p ct dfl thr s c
  work _ _ x := x = .on (p.resource s)
  key _ := some (.tag (p.dom s))

/-- **For `on(sch, c)`, the key is right.** -/
theorem Algo.on1_keyOK (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (thr : Bool) (s : Sch) (c : Beh Sch R D)
    (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.on1 p ct dfl thr s c).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.on1] at hd
  cases hd
  exact ⟨_, hx, Dom.Covers.tag_self ct _⟩

/-- That is also the domain in which `starts_on(sch, c)`, the inner sender
of what `on(sch, c)` is replaced with, is looked up. -/
theorem Algo.on1_key_eq_startsOn (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) (e : StartEnv Sch D) :
    (Algo.on1 p ct dfl thr s c).key e
      = (Algo.startsOn p ct dfl thr s c).key e :=
  rfl

/-- `on(c, sch, k)` for `transform_sender`: the results of `c` are
transferred to `sch`'s resource, and `k`'s sender is started there. It
answers `get_completion_domain<void>` with `sch`'s domain. -/
def Algo.on2 (p : Places Sch R D) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : Algo Sch R D where
  beh := Beh.on2 p c s k
  work _ _ x := x = .on (p.resource s)
  key _ := some (.tag (p.dom s))

omit [DecidableEq D] in
/-- **For `on(c, sch, k)`, the key is right.** -/
theorem Algo.on2_keyOK (p : Places Sch R D) (ct : D → D → Option D)
    (c : Beh Sch R D) (s : Sch) (k : Beh Sch R D → Beh Sch R D)
    (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.on2 p c s k).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.on2] at hd
  cases hd
  exact ⟨_, hx, Dom.Covers.tag_self ct _⟩

end Algo

/-! ### Example: `on` with no scheduler to return to

`let_error(pred, [](auto) { return on(o, just()); })` over the places of
`Let.lean`'s second example: two schedulers `o` (`false`) and `a` (`true`).
The predecessor completes with an error on `a` and has no error completion
scheduler, so the sender the function returns is not told on which scheduler
it is started. -/

section ExIn

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `on(o, just())`. -/
def exOnNested : Beh Bool Bool Unit :=
  Beh.on1 twoPlaces ct dfl false false (Beh.just twoPlaces dfl .value)

/-- The nested `on` is started on `a`, where the predecessor completes. -/
theorem exOnIn_started :
    (ex2Pred ct).sites ex2Env (.on false) .error (.on true) :=
  ex2_pred_site ct

/-- **The nested `on` is ill-formed**: it has no scheduler to return to. -/
theorem exOnIn_illformed (t : Tag) :
    (exOnNested ct dfl).has
      (letEnv ex2Env ((ex2Pred ct).sched ex2Env .error)
        ((ex2Pred ct).dom ex2Env .error)) t = false :=
  rfl

end ExIn

/-! ### Examples over two domains

The places of `Dispatch.lean`: schedulers `b` (`false`) and `a` (`true`), on
two resources in two unrelated domains. The receiver's start scheduler is
`b`. -/

section ExDom

variable (dfl : Option Bool)

/-- `on(a, c)`, where `c` is `continues_on(just(), b)`. -/
def exOn1 : Algo Bool Bool Bool :=
  Algo.on1 domPlaces discreteCt dfl false true (onB dfl)

/-- The set-value pass dispatches on `a`'s domain, where `c` is started. -/
theorem exOn1_key :
    (exOn1 dfl).completionDomain domEnv = some (.tag true) :=
  rfl

/-- Its value completion domain is `b`'s, where `on` completes. -/
theorem exOn1_value_dom :
    (exOn1 dfl).beh.dom domEnv .value = some (.tag false) :=
  rfl

/-- `on(schedule(b), a, k)`, where `k` does nothing. -/
def exOn2 : Algo Bool Bool Bool :=
  Algo.on2 domPlaces (Beh.schedule domPlaces false) true id

/-- The set-value pass dispatches on `a`'s domain, where `k`'s sender is
started. -/
theorem exOn2_key : exOn2.completionDomain domEnv = some (.tag true) :=
  rfl

/-- Its value completion domain is `b`'s, where `on` completes. -/
theorem exOn2_value_dom : exOn2.beh.dom domEnv .value = some (.tag false) :=
  rfl

/-- `on(c, a, k)`, where `c` completes with a value on `b` and with an error
on `a`, and `k` does nothing. -/
def exOn2Err : Beh Bool Bool Bool :=
  Beh.on2 domPlaces perChannel true id

/-- `c` completes with an error on `a`. -/
theorem exOn2_child_error :
    perChannel.sites domEnv (.on false) .error (.on true) :=
  rfl

/-- **The error is delivered on `b`**, the resource of `c`'s value
completion scheduler, and not on `a`, where `c` completed. -/
theorem exOn2_error :
    exOn2Err.sites domEnv (.on false) .error (.on false) := by
  simp [exOn2Err, Beh.on2, Beh.withSched, Beh.pick, perChannel,
    Beh.continuesOn, atCO, hasCO, Has.any, domPlaces]

end ExDom

end StdExec
