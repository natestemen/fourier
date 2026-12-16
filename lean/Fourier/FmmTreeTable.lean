import Fourier.FmmTreeAmplitude

/-!
# Rounded sparse prefix sums as exact integer rotation controls
-/

noncomputable section
namespace Fourier.Fmm.Tree
open FiniteExterior Real ExteriorAngles Finset CliffordT
open CliffordT.Boolean.Arithmetic.Cordic

variable {a : Plan} {n m : ℕ} {Z : Type*}

theorem turn_rounded (a : Plan) {l r : ℝ} {u v : ℕ}
    (hl : Rel (a.u/16) l (decode a u)) (hr : Rel (a.u/16) r (decode a v)) :
    Fmm.Gate.Close a (desired true u (u+v)) (turn l r) := by
  have hs := a.unit_small
  have ha := hl.add hr
  have sum : decode a u + decode a v = decode a (u+v) := by
    unfold decode; rw [Nat.cast_add,add_div]
  rw [sum] at ha
  rcases ha.1.eq_or_lt with e|e
  · have h : decode a (u+v) = 0 := by
      have q := ha.interval
      rw [←e] at q
      linarith
    have hz : u+v = 0 := by
      rw [decode,div_eq_zero_iff] at h
      exact_mod_cast h.resolve_right (by positivity)
    have hv : v = 0 := by omega
    simp [Fmm.Gate.Close,turn,←e,desired,hv,sq_nonneg]
  have hp : 0 < decode a (u+v) := (mul_pos (by linarith) e).trans_le ha.interval.1
  have hn : 0 < (u:ℝ)+v := by
    unfold decode at hp
    rw [Nat.cast_add] at hp
    exact (div_pos_iff_of_pos_right (by positivity)).mp hp
  have eq (w : ℕ) : decode a w / (decode a u + decode a v) = (w:ℝ)/((u:ℝ)+v) := by
    rw [sum,decode,decode,Nat.cast_add]
    field_simp
  have err := (tree a hl hr e).distance (by linarith)
  rw [eq,eq] at err
  have co := turn_spec hl.1 hr.1 e
  rw [Fmm.Gate.Close,co.1,co.2]
  rcases eq_or_ne v 0 with hv|hv
  · subst v
    have hu : (u:ℝ) ≠ 0 := by simpa using hn.ne'
    simpa [desired,div_self hu] using err
  · have lt : u < u+v := by omega
    have h := Probability.target_coefficients lt
    rw [desired,if_pos rfl,if_pos lt,h.1,h.2,Nat.add_sub_cancel_left,Nat.cast_add]
    exact err

/-- All masses are stored with the same binary point. -/
structure Table [Fintype Z] (a : Plan) (T : Tree n m Z) where
  value : Bits n → Z → ℕ
  relative : ∀ x z, Rel (a.u/16) (T.weight x z ^ 2) (decode a (value x z))
  width : ∀ x z, value x z < 2^(a.B+2*a.d+1)
  capacity : Fintype.card Z ≤ a.K

namespace Table
variable [Fintype Z] {T : Tree n m Z} (b : Table a T)

def first (i : Fin m) (x : Bits n) := ∑ z ∈ T.child i x false, b.value x z
def second (i : Fin m) (x : Bits n) := ∑ z ∈ T.child i x true, b.value x z
def total (i : Fin m) (x : Bits n) := ∑ z ∈ T.node (i.val+1) x, b.value x z

theorem total_eq (i : Fin m) (x : Bits n) :
    b.total i x = b.first i x + b.second i x := by
  classical
  have dis : Disjoint (T.child i x false) (T.child i x true) := by
    rw [Finset.disjoint_left]
    intro z h g
    have := ((T.mem_child _ _ _ _).mp h).2
    have := ((T.mem_child _ _ _ _).mp g).2
    grind
  have e : T.child i x false ∪ T.child i x true = T.node (i.val+1) x := by
    ext z
    rw [mem_union,T.mem_child,T.mem_child]
    cases T.label z i <;> simp
  rw [total,first,second,←sum_union dis,e]

theorem fits (i : Fin m) (x : Bits n) :
    b.first i x < 2^a.R ∧ b.total i x < 2^a.R := by
  have e : b.total i x < 2^a.R :=
    sum_cap _ _ ((card_le_univ _).trans b.capacity) (fun z _ => b.width x z)
  exact ⟨by rw [total_eq] at e; omega,e⟩

theorem close (i : Fin m) (x : Bits n) :
    Fmm.Gate.Close a (desired true (b.first i x) (b.total i x)) (T.theta i x) := by
  rw [b.total_eq]
  exact turn_rounded a (selected _ _ _ (b.relative x) (T.child i x false))
    (selected _ _ _ (b.relative x) (T.child i x true))

end Table
end Fourier.Fmm.Tree
