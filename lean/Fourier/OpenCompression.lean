import Fourier.OpenProduct
import Fourier.SliceBridge

/-!
# The actual grouped input encoder with both endpoint inverses removed

The two arbitrary endpoint fills are copied. Their values do not enter
the direct kernel, which uses old skew words, matching assignments, and
the relative permutation of the old column slots.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Contents Young EndSpace

namespace Packet
variable {L R K D L' R' : YoungDiagram} {d d' : ℕ}
  (u : Packet L R K d) (v : Packet L R D d)
  (T T' : Fill R) (U U' : Fill L)

def ket : Young.Cut.Space L.card d := fun b => Young.Cut.atRight U (u.physical T (reference K) b)

theorem ket_overlap :
    (∑ b, ∑ l, conj (u.ket T U b l) * v.ket T' U' b l) =
      if (T,U) = (T',U') then u.compare v else 0 := by
  have one (b : Full L d) :
      (∑ l, conj (u.ket T U b l) * v.ket T' U' b l) =
        if U = U' then
          ∑ P, conj (u.physical T (reference K) b P) * v.physical T' (reference D) b P else 0 := by
    rw [Fintype.sum_sigma,Fintype.sum_eq_single (⟨L,rfl⟩ : Shape L.card)]
    · rw [Fintype.sum_prod_type]
      by_cases e : U = U'
      · subst U'
        simp [ket,Young.Cut.atRight,apply_ite (conj : ℂ → ℂ),ite_mul]
      · simp only [if_neg e]
        refine Finset.sum_eq_zero fun P _ => Finset.sum_eq_zero fun Z _ => ?_
        by_cases a : Z = U
        · subst Z; simp [ket,Young.Cut.atRight,e]
        · simp [ket,Young.Cut.atRight,a]
    · intro B ne
      simp [ket,Young.Cut.atRight,ne]
  simp_rw [one]
  rw [Finset.sum_ite_irrel,Finset.sum_const_zero,← overlap,compare_eq]
  simp only [Prod.mk.injEq]
  split_ifs <;> simp_all

def transport (u : Packet L R K d) (hl : L = L') (hr : R = R') (hd : d = d') :
    Packet L' R' K d' := by subst L' R' d';exact u

def ends (hl : L = L') (hr : R = R') (a : Fill R × Fill L) : Fill R' × Fill L' :=
  (hr ▸ a.1,hl ▸ a.2)

theorem ket_move (hl : L = L') (hr : R = R') (hd : d = d') (a : Fill R × Fill L) :
    Slice.moveMask (congrArg YoungDiagram.card hl) hd (u.ket a.1 a.2) =
      (u.transport hl hr hd).ket (ends hl hr a).1 (ends hl hr a).2 := by
  subst L' R' d'
  rfl

end Packet

namespace Inbound
variable {g : Geometry} {r q : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

theorem entry_ket (T : Fill g.right) (U : Fill g.left) :
    boundaryInput s (Pi.single ((T,U),x) 1) = (data s x).ket T U := by
  funext b l
  change entry s ((T,U),x) (b,l) = _
  change Label g.left.card at l
  obtain ⟨B,P,Z⟩ := l
  by_cases e : B = (⟨g.left,rfl⟩ : Shape g.left.card)
  · subst B
    refine (entry_packet s x T U P Z (Packet.reference _) b).trans ?_
    simp [Packet.ket,Young.Cut.atRight,mul_ite]
  · rw [entry_off s T U x b _ (fun h => e (Subtype.ext h))]
    simp [Packet.ket,Young.Cut.atRight,e]

end Inbound
end Fourier.RectangleSchedule.Geometry


namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Geometry EndSpace Inbound Contents Young
variable {g h : Geometry} {r q r' q' : ℕ}
  (s : g.Opposite r q) (t : h.Opposite r' q') (hl : g.left = h.left)
  (hr : g.right = h.right) (top : h.rank q' = g.rank q)

def baseEq {g h : Geometry} (hl : g.left = h.left) : g.rank 0 = h.rank 0 :=
  congrArg YoungDiagram.card hl

def directInput (x : g.OpenInput r q) (y : h.OpenInput r' q') :=
  conj (((data s x).transport hl hr (rest_eq (baseEq hl) top)).compare (data t y))

/-- Matrix elements of the actual encoder on the two geometries. -/
theorem compressInput_direct (x : g.OpenInput r q) (y : h.OpenInput r' q')
    (a : g.Ends) (b : h.Ends) :
    compressInput s t (baseEq hl) top (Pi.single (a,x) 1) (b,y) =
      if Packet.ends hl hr a = b then directInput s t hl hr top x y else 0 := by
  change (∑ l : Index h q', conj (entry t (b,y) l) *
    position (baseEq hl) top (boundaryInput s (Pi.single (a,x) 1)) l.1 l.2) = _
  simp only [entry]
  rw [Fintype.sum_prod_type]
  have ht := entry_ket t y b.1 b.2
  have hs := entry_ket s x a.1 a.2
  rw [show (b.1,b.2) = b from rfl] at ht
  rw [show (a.1,a.2) = a from rfl] at hs
  simp only [ht,hs,position]
  let X := (data s x).transport hl hr (rest_eq (baseEq hl) top)
  let A := Packet.ends hl hr a
  have move := (data s x).ket_move hl hr (rest_eq (baseEq hl) top) a
  erw [move]
  have eq := congrArg (conj : ℂ → ℂ) (X.ket_overlap (data t y) A.1 b.1 A.2 b.2)
  rw [apply_ite (conj : ℂ → ℂ),map_zero] at eq
  refine Eq.trans ?_ eq
  simp only [map_sum,map_mul,starRingEnd_self_apply]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _


/-- The direct sum over the matched sectors is coherent in both
external tableau registers and the input chain. -/
theorem compressInput_sum (v : g.Ends × g.OpenInput r q → ℂ) (b : h.Ends) (y : h.OpenInput r' q') :
    compressInput s t (baseEq hl) top v (b,y) =
      ∑ a : g.Ends, ∑ x, v (a,x) *
        (if Packet.ends hl hr a = b then directInput s t hl hr top x y else 0) := by
  have decomp : v = ∑ z, v z • (Pi.single z 1 : g.Ends × g.OpenInput r q → ℂ) := by
    funext z
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [decomp,map_sum,Finset.sum_apply,Fintype.sum_prod_type]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul,compressInput_direct s t hl hr top]

end Fourier.RectangleSchedule.UnitGrid.Slice
