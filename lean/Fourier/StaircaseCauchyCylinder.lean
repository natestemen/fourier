import Fourier.StaircaseCauchyPrefix

/-!
# A clean partner field and its sparse output

The seed specifies every bit except the partner coordinate, initially
zero. The geometric tree contributes a packet to the partner wires and
leaves the seed untouched for an empty block. A real partner may itself
have the all-zero address, so this identity keeps both summands.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect
variable {a : Plan} {n m g : ℕ} {Z : Type} [Fintype Z]
    (w : Fin m ↪ Fin n)

def erase (x : Bits n) := fill w x (fun _ => false)

theorem erase_read (x : Bits n) (j : Fin m) : erase w x (w j) = false :=
  fill_apply _ _ _ _

theorem erase_other (x : Bits n) {i : Fin n} (e : ∀ j, i ≠ w j) :
    erase w x i = x i :=
  fill_outside _ _ _ _ (fun ⟨j,h⟩ => e j h.symm)

theorem erase_flip (x : Bits n) (i : Fin m) : erase w (CliffordT.flip (w i) x) = erase w x := by
  funext j
  by_cases h : ∃ l, w l = j
  · obtain ⟨l,rfl⟩ := h; rw [erase_read,erase_read]
  · rw [erase,erase,fill_outside _ _ _ _ h,fill_outside _ _ _ _ h,
      flip_other (fun e => h ⟨i,e.symm⟩)]

theorem erase_id {x : Bits n} (h : ∀ j, x (w j) = false) : erase w x = x := by
  rw [erase,show (fun _ : Fin m => false) = x ∘ w from funext fun j => (h j).symm,fill_self]

theorem fill_eq {x b : Bits n} (blank : ∀ j, b (w j) = false) (y : Bits m) :
    x = fill w b y ↔ erase w x = b ∧ x ∘ w = y := by
  constructor
  · rintro rfl
    refine ⟨?_,funext fun i => fill_apply _ _ _ _⟩
    funext j
    by_cases h : ∃ l, w l = j
    · obtain ⟨l,rfl⟩ := h; rw [erase_read,blank]
    · rw [erase,fill_outside _ _ _ _ h,fill_outside _ _ _ _ h]
  · rintro ⟨rfl,rfl⟩
    funext j
    by_cases h : ∃ l, w l = j
    · obtain ⟨l,rfl⟩ := h; rw [fill_apply]; rfl
    · rw [fill_outside _ _ _ _ h,erase,fill_outside _ _ _ _ h]

theorem erase_command (r : Route n a.d g) (x : Bits n) :
    (r.command (erase r.partner x)).slot = (r.command x).slot ∧
    (r.command (erase r.partner x)).query = (r.command x).query := by
  refine ⟨congrArg Boolean.Compare.value (funext fun i => erase_other _ _ (r.noAddr i)),
    funext fun i => erase_other _ _ (r.noSource i)⟩

variable (tree : Tree n m Z) (b : Bits n) (blank : ∀ i, b (tree.wire i) = false)

def packet (v : Z → ℝ) : State n :=
  (∑ z, (Fmm.Packet.sample v z:ℂ) • ket (fill tree.wire b (tree.label z))) +
    (Fmm.Packet.miss v:ℂ) • ket b

include blank in
omit [Fintype Z] in
theorem seed_value (x : Bits n) :
    ket b x = if erase tree.wire x = b then (tree.initial x:ℂ) else 0 := by
  have blank' : tree.ready m b := fun i _ => blank i
  by_cases ex : x = b
  · subst x
    simp [ket,EuclideanSpace.basisFun_apply,Tree.initial,blank',erase_id tree.wire blank]
  have lose (e : erase tree.wire x = b) : ¬ tree.ready m x :=
    fun h => ex ((erase_id tree.wire (fun i => h i i.isLt)).symm.trans e)
  simp only [ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,if_neg ex,Tree.initial]
  split <;> simp_all

include blank in
theorem packet_value (x : Bits n) (v : Z → ℝ) (agree : erase tree.wire x = b → tree.weight x = v) :
    packet tree b v x = if erase tree.wire x = b then (tree.amplitude 0 x:ℂ) else 0 := by
  rw [packet,PiLp.add_apply,PiLp.smul_apply,seed_value tree b blank,WithLp.ofLp_sum,Finset.sum_apply]
  simp only [PiLp.smul_apply,smul_eq_mul,ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,
    fill_eq tree.wire blank]
  by_cases e : erase tree.wire x = b
  · rw [← agree e]
    by_cases h : ∃ z, x ∘ tree.wire = tree.label z
    · obtain ⟨z,hz⟩ := h
      rw [tree.finish x z hz]
      simp [e,hz,tree.label.injective.eq_iff]
    · push Not at h
      rw [tree.outside x h]
      simp [e,h]
  · simp [e]

end Fourier.Staircase.Cauchy
