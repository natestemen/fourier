import Fourier.OpenCanonical

/-!
# The clean three-register input

Prepare the two old skew words with a common fixed prefix and the
sorted assignment register. The physical matching coordinate chosen
by every thin input is already ordered. Its observed amplitude is
therefore the normalized one, without a projection or a phase.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Edge Contents Young DiagramWindow UnitGrid Strip
variable {r q i j m k n : ℕ} {g : Geometry}

namespace Packet
open Inbound
variable {L R K : YoungDiagram} {d : ℕ} (u : Packet L R K d) {b : Full L d}

theorem in_tail (hb : u.assign b ≠ 0) {a : ℕ} (lo : K.card ≤ a) (hi : a < R.card) :
    L.card ≤ preimage b a := by
  by_contra! h
  have f := u.support b hb
  have hw := wire_preimage b a
  rcases lt_or_ge (preimage b a) K.card with h'|h'
  · have := f.fixed _ h'
    omega
  · have := (f.placed _ h' h).1
    omega

theorem Dense.increasing {u : Packet L R K d} (h : u.Dense) (hb : u.assign b ≠ 0)
    {a c : ℕ} (lo : K.card ≤ a) (ac : a < c) (hi : c < R.card) :
    preimage b a < preimage b c := by
  by_cases small : a < L.card+d
  · have hr := u.in_tail hb lo (ac.trans hi)
    have hl := image_lt (Young.Cut.base b)⁻¹ small
    obtain ⟨f,_,cut⟩ := h _ hr hl.le
    have e := cut b hb _ ((wire_preimage b a).trans_lt (ac.trans hi))
    have v := cut b hb _ ((wire_preimage b c).trans_lt hi)
    rw [wire_preimage] at e v
    exact lt_of_le_of_ne (by omega) (fun eq => ac.ne (image_injective (Young.Cut.base b)⁻¹ eq))
  unfold preimage
  rw [image_ge _ (by omega),image_ge _ (by omega)]
  exact ac

end Packet
namespace Inbound

variable (s : g.Opposite r q) (x : g.OpenInput r q)
  (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

theorem sorted_of_dense {u : Packet g.left g.right (chain x 0) (g.rest q 0)}
    (dense : u.Dense) {b : g.Pending q 0} (hb : u.assign b ≠ 0) : Ordered x b := by
  intro i a c ac
  have lo := (colors x).late i a
  have hi := (((colors x).band i).slot c).isLt.trans_eq (length x (Nat.zero_le q)).symm
  exact dense.increasing hb lo (Nat.add_lt_add_left ac _) hi

theorem row_norm (Q : Fill (chain x 0)) :
    (∑ P, conj (rowState x Q P) * rowState x Q P) = 1 := by
  have h := chain_inner (B := ⟨g.left,rfl⟩) (g := g) (F := EndSpace.inputRows x) (i := r)
    (singleRoot Q) (singleRoot Q) (fun _ h => row_valid x h) (row_top x).symm
  rw [show EndSpace.inputRows x 0 = chain x 0 from rfl,rootDot_single,if_pos rfl] at h
  exact h

abbrev Registers := Fill g.left × Fill g.right × Sorted s x

def prepared (z : Registers s x) :=
  lookup s x (chain x 0) z.1 z.2.1 z.2.2.val.val

theorem prepared_eq (z : Registers s x) :
    prepared s x z = rowState x (Packet.reference _) z.1 * columnState x (Packet.reference _) z.2.1 *
      normalizedMatching s x z.2.2.val.val := by rw [prepared,lookup,if_pos rfl]

include uniform in
theorem prepared_norm : (∑ z, conj (prepared s x z) * prepared s x z) = 1 := by
  rw [Fintype.sum_prod_type]
  have one (P : Fill g.left) (S : Fill g.right) :
      (∑ b : Sorted s x, conj (prepared s x (P,S,b)) * prepared s x (P,S,b)) =
        (conj (rowState x (Packet.reference _) P) * rowState x (Packet.reference _) P) *
          (conj (columnState x (Packet.reference _) S) * columnState x (Packet.reference _) S) := by
    simp only [prepared_eq,map_mul,
      mul_mul_mul_comm (conj (rowState x _ _) * conj (columnState x _ _)) _
        (rowState x _ _ * columnState x _ _),
      ← Finset.mul_sum,sorted_norm s x d uniform,mul_one]
    ring
  simp only [Fintype.sum_prod_type,one,← Finset.mul_sum,column_norm,mul_one,row_norm]

def extract (K : YoungDiagram) (P : Fill g.left) (S : Fill g.right) (b : g.Pending q 0)
    (v : Registers s x → ℂ) :=
  if h : K = chain x 0 ∧ assignment s x b ≠ 0 ∧ Ordered x b then
    v (P,S,⟨⟨b,h.2.1⟩,h.2.2⟩)
  else 0

theorem lookup_prepared {K : YoungDiagram} {u : Packet g.left g.right K (g.rest q 0)}
    (dense : u.Dense) {P : Fill g.left} {S : Fill g.right} {b : g.Pending q 0}
    (p : u.Point (Packet.reference K) P S b) :
    lookup s x K P S b = extract s x K P S b (prepared s x) := by
  by_cases h : K = chain x 0
  · subst K
    have nz : u.assign b ≠ 0 := by rw [p.hits,Pi.single_eq_same];exact one_ne_zero
    by_cases hn : assignment s x b = 0
    · simp [lookup,extract,normalizedMatching,hn]
    · rw [extract,dif_pos ⟨rfl,hn,sorted_of_dense x dense nz⟩];rfl
  simp [lookup,extract,h]

end Inbound
end Fourier.RectangleSchedule.Geometry

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (x : (W.place.active Y).OpenInput W.rowsN W.colsN)
    (y : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true))

include hc in
theorem coefficient_prepared :
    W.coefficient Y sch zR zC hc x y =
      extract (W.contracted_signs Y zR zC) y (chain x 0)
        (rowIndex (g := W.place.active Y) x (W.thin Y))
        (colIndex (g := W.place.active Y) x (W.thin Y))
        (W.matchIndex Y sch zR zC hc x)
        (Inbound.prepared (W.contracted_signs Y zR zC) y) :=
  lookup_prepared (W.contracted_signs Y zR zC) y
    ((dense (W.place.signs Y) x (fun _ _ => W.thin Y _)).transport rfl rfl
      (Slice.rest_eq (g := W.place.active Y) (h := W.contracted Y zR zC)
        rfl (W.contracted_top Y zR zC sch hc)))
    ((Inbound.literal (W.place.signs Y) x (W.thin Y) (Packet.reference _ )).transport rfl rfl
      (Slice.rest_eq (g := W.place.active Y) (h := W.contracted Y zR zC)
        rfl (W.contracted_top Y zR zC sch hc)))

theorem prepared_unit :
    (∑ z, conj (Inbound.prepared (W.contracted_signs Y zR zC) y z) *
      Inbound.prepared (W.contracted_signs Y zR zC) y z) = 1 :=
  Inbound.prepared_norm (W.contracted_signs Y zR zC) y (W.orient true) (fun _ _ => rfl)

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
