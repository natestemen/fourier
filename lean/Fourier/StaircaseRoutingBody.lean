import Fourier.StaircaseRoutingError
import Fourier.StaircaseRoutingWalk
import Fourier.StaircaseBody

/-!
# Routed events as a piece of an invocation

For a fixed schedule, event errors add along the chronological ideal path.
The schedules run in superposition, so the charge to the containing body
is the worst path sum. Scratch and payloads are included in both endpoints.
-/

noncomputable section
namespace Fourier.Staircase.Routing
open CliffordT

variable {n m r t D C s k u : ℕ} {ι : Type*} [Fintype ι]

inductive Path (m r t : ℕ) :
    State (t+m*r) → List (Event m r) → State (t+m*r) → ℝ → Prop where
  | nil (x) : Path m r t x [] x 0
  | step {x y z : State (t+m*r)} {e : Event m r} {es : List (Event m r)} {δ ε : ℝ}
      (norm : ‖y‖ = ‖x‖)
      (localError : dist (eval (e.direct t) x) y ≤ δ * ‖x‖)
      (tail : Path m r t y es z ε) :
      Path m r t x (e::es) z (δ+ε)

theorem Path.bound {x z : State (t+m*r)} {es : List (Event m r)} {δ : ℝ}
    (h : Path m r t x es z δ) :
    dist (eval (direct t es) x) z ≤ δ*‖x‖ := by
  induction h with
  | nil => simp [direct]
  | @step x y z e es δ ε norm err _ ih =>
    rw [direct_cons,eval_append,add_mul]
    apply (dist_triangle _ (eval (direct t es) y) _).trans
    rw [(eval (direct t es)).isometry.dist_eq]
    rw [norm] at ih
    exact add_le_add err ih

theorem Path.append {x y z : State (t+m*r)} {es fs : List (Event m r)} {δ ε : ℝ}
    (h : Path m r t x es y δ) (h' : Path m r t y fs z ε) :
    Path m r t x (es ++ fs) z (δ+ε) := by
  induction h with
  | nil => simpa using h'
  | step norm err _ ih =>
    rw [add_assoc,List.cons_append]
    exact .step norm err (ih h')

/-- Insert an event already verified on its ideal image. The event may
have an arbitrary norm input, since a sector need not be normalized. -/
theorem Path.ofSlot {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V]
    {L H : V →ₗᵢ[ℂ] State (t+m*r)} (job : Slot L H) {e : Event m r}
    (word : job.word = e.direct t) (ξ : V) :
    Path m r t (L ξ) [e] (H ξ) job.error := by
  have err := job.clean ξ
  rw [word] at err
  have eq : ‖H ξ‖ = ‖L ξ‖ := by rw [H.norm_map,L.norm_map]
  have bound : dist (eval (e.direct t) (L ξ)) (H ξ) ≤ job.error * ‖L ξ‖ := by
    rw [L.norm_map]; exact err
  simpa only [add_zero] using Path.step eq bound (Path.nil (m := m) (r := r) (t := t) (H ξ))

theorem Path.exactEvent (e : Event m r) (x : State (t+m*r)) :
    Path m r t x [e] (eval (e.direct t) x) 0 := by
  simpa only [add_zero] using Path.step (e := e) (δ := 0)
    ((eval (e.direct t)).norm_map x) (by simp)
    (Path.nil (m := m) (r := r) (t := t) (eval (e.direct t) x))

structure Contract (ι : Type*) [Fintype ι] (ts : List (Batch n m r D C s k))
    (a b : Point u (n+tape s D C+m*r)) (δ : ℝ) where
  labels : ι → Bits n
  inj : Function.Injective labels
  es : ι → List (Event m r)
  laws : ∀ i, Executes ts (labels i) (es i)
  src : ι → Logical u → State (n+tape s D C+m*r)
  dst : ι → Logical u → State (n+tape s D C+m*r)
  src_mem : ∀ i ξ, src i ξ ∈ sector m r (tape s D C) (labels i)
  dst_mem : ∀ i ξ, dst i ξ ∈ sector m r (tape s D C) (labels i)
  input : ∀ ξ, (∑ i, src i ξ) = a.view ξ
  output : ∀ ξ, (∑ i, dst i ξ) = b.view ξ
  pos : 0 ≤ δ
  steps : ∀ i ξ, ∃ ε, ε ≤ δ ∧ Path m r (n+tape s D C) (src i ξ) (es i) (dst i ξ) ε

variable {a b z : Point u (n+tape s D C+m*r)} {ts : List (Batch n m r D C s k)}
    {δ : ℝ} {P : Machine.Program} {spec : Requests u (n+tape s D C+m*r)}
    {cs : List Call} {p R g M w j cost : ℕ}

def Contract.slot (h : Contract ι ts a b δ) (hm : k ≤ m) (hk : 0 < k) (hs : k ≤ s) :
    Slot a.view b.view where
  word := emit hm hk hs ts
  error := δ
  nonneg := h.pos
  clean := by
    intro ξ
    have err := sector_error hm hk hs ts h.inj h.es h.laws
      (fun i => h.src i ξ) (fun i => h.dst i ξ)
      (fun i => h.src_mem i ξ) (fun i => h.dst_mem i ξ) h.pos (fun i => by
        obtain ⟨ε,hε,chain⟩ := h.steps i ξ
        exact chain.bound.trans (mul_le_mul_of_nonneg_right hε (norm_nonneg _)))
    rw [h.input,h.output,a.view.norm_map] at err
    exact err

theorem Contract.piece (h : Contract ι ts a b δ) (hm : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (run : Machine.Run P a.pc b.pc ((emit hm hk hs ts).map Machine.token) cost)
    (ok : δ ≤ (j:ℝ)*tol (localBits u p R))
    (tail : Body P spec p R b z cs g t M w) :
    Body P spec p R a z cs ((emit hm hk hs ts).length+g) (cost+t) (j+M) w :=
  .piece (h.slot hm hk hs) run ok tail

/-- Gate rates can be checked on any one schedule. The padding and the
dependence of the requests on labels leave the event word count unchanged. -/
theorem Executes.per_event {H e : ℕ} {x : Bits n} {es : List (Event m r)}
    (h : Executes ts x es) (len : es.length ≤ e)
    (price : ∀ a ∈ es, a.word.length ≤ k*(H*D^7)) :
    (Routing.events ts : ℝ) ≤ (e:ℝ)*k*(H*(D:ℝ)^7) := by
  have h₁ : Routing.events ts ≤ e*k*(H*D^7) := by
    rw [h.events,Nat.mul_assoc]
    refine (List.sum_le_card_nsmul _ (k*(H*D^7)) ?_).trans ?_
    · intro l hl
      obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hl
      exact price a ha
    · rw [List.length_map,smul_eq_mul]
      exact Nat.mul_le_mul_right _ len
  exact_mod_cast h₁

variable {c : Call} {e K H : ℕ}

theorem Contract.sizes (h : Contract ι ts a b δ) (i : ι) (hv : c.Valid)
    (bank : (s:ℝ) ≤ K*(c.width:ℝ)) (count : (e:ℝ) ≤ K*(c.width:ℝ))
    (request : (k:ℝ) ≤ K*scale c) {desc : ℕ}
    (controls : (desc:ℝ) ≤ c.live*(K*(D:ℝ)^6))
    (len : (h.es i).length ≤ e) (price : ∀ a ∈ h.es i, a.word.length ≤ k*(H*D^7)) :
    Sizes c K H C D s k e desc (events ts) :=
  ⟨hv,bank,count,request,controls,(h.laws i).per_event len price⟩

/-- Apply the same charge to the moving vertex. Its pads use the public
event capacity e, even when the column endpoints depend on the sector. -/
theorem Contract.walk (h : Contract ι ts a b δ) (i : ι) (hv : c.Valid)
    (bank : (s:ℝ) ≤ K*(c.width:ℝ)) (count : (e:ℝ) ≤ K*(c.width:ℝ))
    (request : (k:ℝ) ≤ K*scale c) {desc : ℕ}
    (controls : (desc:ℝ) ≤ c.live*(K*(D:ℝ)^6))
    {start j : ℕ} {cols : List (ℕ × ℕ)} (legal : Walk.fits start cols)
    (cap : 3*(Walk.cells j cols).length + start + cols.length ≤ e)
    (event : Walk.Action → Event m r)
    (plan : h.es i = (Walk.actions start j cols).map event)
    (price : ∀ a, (event a).word.length ≤ k*(H*D^7)) :
    Sizes c K H C D s k e desc (events ts) := by
  refine h.sizes i hv bank count request controls ?_ ?_
  · rw [plan,List.length_map]
    exact (Walk.bound j legal).trans cap
  · rw [plan]
    intro a ha
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp ha
    exact price x

end Fourier.Staircase.Routing
