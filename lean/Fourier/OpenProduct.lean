import Fourier.OpenRelative

/-!
# Direct product of the two open input maps

All endpoint masks and endpoint Fourier transforms cancel. What's left
is a contraction of old skew words and the two matching shuffles. The
formula is exact for any two subdivisions of the same physical sides.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Packet
open UnitGrid Contents Young Young.StripSeed
variable {L R K D : YoungDiagram} {d : ℕ}
  (u : Packet L R K d) (v : Packet L R D d)
  (T T' : Fill R) (Q : Fill K) (Q' : Fill D)

def pair (b c : Full L d) :=
  ∑ a : Old K R, ∑ P, conj (u.before T Q a P) *
    ∑ z : Old D R, if wire z ∘ wire c = wire a ∘ wire b then v.before T' Q' z P else 0

def overlap := ∑ b : Full L d, ∑ P, conj (u.physical T Q b P) * v.physical T' Q' b P

theorem overlap_pairs :
    u.overlap v T T' Q Q' =
      ∑ b, conj (u.assign b) * ∑ c, v.assign c * u.pair v T T' Q Q' b c := by
  let part := fun P : Fill L => fun b c : Full L d => fun a : Old K R =>
    conj (u.before T Q a P) *
      ∑ z : Old D R, if wire z ∘ wire c = wire a ∘ wire b then v.before T' Q' z P else 0
  have one (P : Fill L) :
      (∑ m, conj (u.physical T Q m P) * v.physical T' Q' m P) =
        ∑ b, conj (u.assign b) * ∑ c, v.assign c * ∑ a, part P b c a := by
    simp_rw [v.physical_eq T' Q']
    rw [u.physical_read T Q P (fun f => v.atWire T' Q' f P)]
    apply Finset.sum_congr rfl
    intro b _
    apply congrArg (conj (u.assign b) * ·)
    simp only [atWire,Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun a _ => ?_
    simp only [part,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intros;ring
  rw [overlap,Finset.sum_comm]
  simp_rw [one]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [← Finset.mul_sum,Finset.sum_comm]
  apply congrArg (conj (u.assign b) * ·)
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [← Finset.mul_sum,Finset.sum_comm]
  rfl

theorem pair_off (ne : K ≠ D) {b c : Full L d} (hb : u.assign b ≠ 0) (hc : v.assign c ≠ 0) :
    u.pair v T T' Q Q' b c = 0 := by
  unfold pair
  simp only [Finset.mul_sum,higher_zero u v T T' Q Q' hb hc ne,Finset.sum_const_zero]

theorem overlap_off (ne : K ≠ D) : u.overlap v T T' Q Q' = 0 := by
  rw [overlap_pairs]
  refine Finset.sum_eq_zero fun b _ => ?_
  by_cases hb : u.assign b = 0
  · simp [hb]
  refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun c _ => ?_)
  by_cases hc : v.assign c = 0
  · simp [hc]
  rw [pair_off u v T T' Q Q' ne hb hc,mul_zero]

variable (w : Packet L R K d)

def rowProduct := ∑ P, conj (u.rows Q P) * w.rows Q P
def colProduct (p : RelativePerm K R) := ∑ S, conj (u.col Q S) * w.transfer Q p S

theorem pair_relative {b c : Full L d} {p : RelativePerm K R} (hp : Relative K R b c p) :
    u.pair w T T' Q Q b c = u.rowProduct Q w *
      ((if T = T' then 1 else 0) * u.colProduct Q w p) := by
  have e (a z : Old K R) : wire z ∘ wire c = wire a ∘ wire b ↔ z = Young.Cut.rename p a :=
    eq_comm.trans ((hp.join_iff a z).trans eq_comm)
  unfold pair
  simp only [e,Finset.sum_ite_eq',Finset.mem_univ,if_true]
  simp_rw [u.before_inner T Q w T']
  rw [← Finset.mul_sum,u.inverse_relative T T' Q w hp.1]
  rfl


def link (b c : Full L d) : ℂ :=
  if rel : ∃ p, Relative K R b c p then u.colProduct Q w rel.choose else 0

theorem link_at {b c : Full L d} {p : RelativePerm K R} (hp : Relative K R b c p) :
    u.link Q w b c = u.colProduct Q w p := by
  have h : ∃ a, Relative K R b c a := ⟨p,hp⟩
  rw [link,dif_pos h,h.choose_spec.unique hp]

theorem pair_link {b c : Full L d} (hb : u.assign b ≠ 0) (hc : w.assign c ≠ 0) :
    u.pair w T T' Q Q b c =
      u.rowProduct Q w * ((if T = T' then 1 else 0) * u.link Q w b c) := by
  by_cases rel : ∃ p, Relative K R b c p
  · obtain ⟨p,hp⟩ := rel
    rw [link_at _ _ _ hp,pair_relative _ _ _ _ _ hp]
  have off (z a : Old K R) : wire z ∘ wire c ≠ wire a ∘ wire b :=
    fun e => rel (relative_of_join u w hb hc e.symm)
  simp [link,rel,pair,off]

/-- The direct skew and matching coefficient. No inverse transform
or ambient Fourier coefficient occurs. -/
def direct := u.rowProduct Q w *
  ∑ b, conj (u.assign b) * ∑ c, w.assign c * u.link Q w b c

theorem overlap_eq :
    u.overlap w T T' Q Q = (if T = T' then 1 else 0) * u.direct Q w := by
  rw [overlap_pairs,direct]
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  apply Finset.sum_congr rfl
  intro c _
  by_cases hb : u.assign b = 0
  · simp [hb]
  by_cases hc : w.assign c = 0
  · simp [hc]
  rw [pair_link u T T' Q w hb hc]
  ring

def reference (K : YoungDiagram) : Fill K := Classical.choice (tableau_nonempty _)

def compare : ℂ := if e : D = K then u.direct (reference K) (e ▸ v) else 0

theorem compare_eq :
    u.overlap v T T' (reference K) (reference D) =
      (if T = T' then 1 else 0) * u.compare v := by
  by_cases e : D = K
  · subst D
    rw [compare,dif_pos rfl]
    exact overlap_eq _ _ _ _ _
  rw [compare,dif_neg e,mul_zero]
  exact overlap_off _ _ _ _ _ _ (Ne.symm e)

end Fourier.RectangleSchedule.Geometry.Packet
