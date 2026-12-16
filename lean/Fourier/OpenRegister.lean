import Fourier.OpenCoisometry

/-!
# Recovering the thin input from the clean registers

The valley, the two skew words and the physical assignment distinguish
all thin inputs. Every nonzero prepared triple is attained. This gives
a reversible relabeling at every grouped basis vector, with the exact
signed coefficient preserved by the relabeling.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Geometry Geometry.EndSpace Geometry.Inbound Edge Contents Young Strip
variable {g : Geometry} {r q : ℕ} (s : g.Opposite r q) (thin : ∀ e, g.capacity e ≤ 1)
  (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

include thin uniform in
theorem own_lookup (x y : g.OpenInput r q) :
    lookup s y (chain x 0) (rowIndex x thin) (colIndex x thin) (ticket s x) =
      if x = y then 1 else 0 := by
  let a : g.Ends := (Packet.reference _,Packet.reference _)
  have he : compressInput s s (baseEq (g := g) (h := g) rfl) rfl (Pi.single (a,x) 1) =
      Pi.single (a,x) 1 := encode_input s _
  have h := congrFun he (a,y)
  rw [compressInput_direct s s rfl rfl rfl,direct_byShuffles s s rfl rfl rfl d
    (fun _ _ => thin _) uniform,byShuffles_lookup s s rfl rfl rfl d thin uniform,
    if_pos (show Packet.ends rfl rfl a = a from rfl)] at h
  have e : conj (lookup s y (chain x 0) (rowIndex x thin) (colIndex x thin) (ticket s x)) =
      if x = y then 1 else 0 := by
    refine h.trans ?_
    simp [Pi.single_apply,eq_comm]
  simpa only [starRingEnd_self_apply,apply_ite (conj : ℂ → ℂ),map_one,map_zero] using
    congrArg (conj : ℂ → ℂ) e

include thin uniform in
theorem input_ext {x y : g.OpenInput r q} (ek : chain x 0 = chain y 0)
    (ep : rowIndex x thin = rowIndex y thin) (eq : colIndex x thin = colIndex y thin)
    (eb : ticket s x = ticket s y) : x = y := by
  have h := own_lookup s thin d uniform x y
  rw [ek,ep,eq,eb,own_lookup s thin d uniform y y,if_pos rfl] at h
  exact of_not_not fun ne => one_ne_zero (h.trans (if_neg ne))

end Fourier.RectangleSchedule.UnitGrid.Slice

namespace Fourier.RectangleSchedule.Geometry
variable {A B : Type} [Fintype A] [Fintype B]

abbrev Occupied (v : A → ℂ) := {a // v a ≠ 0}

private theorem occupied_mass (v : A → ℂ)
    (h : (∑ a, conj (v a) * v a) = 1) : (∑ a : Occupied v, Complex.normSq (v a.val)) = 1 := by
  have t : (∑ a, Complex.normSq (v a)) = 1 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_sum,Complex.ofReal_one,← h]
    exact Finset.sum_congr rfl fun _ _ => (Complex.mul_conj _).symm.trans (mul_comm _ _)
  rw [← t]
  exact Fintype.sum_of_injective _ Subtype.val_injective _ _
    (fun a ha => by
      have e : v a = 0 := of_not_not fun ne => ha ⟨⟨a,ne⟩,rfl⟩
      simp [e]) (fun _ => rfl)

theorem occupied_bijective {u : A → ℂ} {v : B → ℂ}
    (hu : (∑ a, conj (u a) * u a) = 1) (hv : (∑ b, conj (v b) * v b) = 1)
    (f : Occupied u → Occupied v) (inj : Function.Injective f)
    (he : ∀ a, v (f a).val = u a.val) : Function.Bijective f := by
  refine ⟨inj,?_⟩
  intro b
  by_contra no
  let w := fun z : Occupied v =>
    if z ∈ Set.range f then Complex.normSq (v z.val) else 0
  have h : (∑ z, w z) = 1 := by
    rw [← occupied_mass u hu]
    symm
    refine Fintype.sum_of_injective _ inj _ _ (fun z hz => if_neg hz) ?_
    intro a
    rw [show w (f a) = _ from if_pos (Set.mem_range_self a),he]
  have lt : (∑ z, w z) < ∑ z : Occupied v, Complex.normSq (v z.val) := by
    apply Finset.sum_lt_sum
    · intro z _
      dsimp only [w]
      split
      · exact le_rfl
      · exact Complex.normSq_nonneg _
    exact ⟨b,Finset.mem_univ _,by
      rw [show w b = 0 from if_neg (show b ∉ Set.range f from no)]
      exact Complex.normSq_pos.mpr b.property⟩
  rw [h,occupied_mass v hv] at lt
  exact (lt_irrefl _ lt).elim

end Fourier.RectangleSchedule.Geometry

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (y : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true))

include hc in
abbrev Matched := Occupied (W.groupedColumn Y sch zR zC hc y)

abbrev Drawn := Occupied (Inbound.prepared (W.contracted_signs Y zR zC) y)

variable (x : W.Matched Y sch zR zC hc y)

include hc in
theorem labels_valid :
    chain x.val 0 = chain y 0 ∧
    assignment (W.contracted_signs Y zR zC) y (W.matchIndex Y sch zR zC hc x.val) ≠ 0 ∧
    Ordered y (W.matchIndex Y sch zR zC hc x.val) := by
  have h : W.coefficient Y sch zR zC hc x.val y ≠ 0 := x.property
  rw [coefficient_prepared,extract] at h
  split at h
  · assumption
  · contradiction

include hc in
def registers : Registers (W.contracted_signs Y zR zC) y :=
  let a := W.labels_valid Y sch zR zC hc y x
  (rowIndex (g := W.place.active Y) x.val (W.thin Y),
    colIndex (g := W.place.active Y) x.val (W.thin Y),
    ⟨⟨W.matchIndex Y sch zR zC hc x.val,a.2.1⟩,a.2.2⟩)

include hc in
theorem registers_entry :
    Inbound.prepared (W.contracted_signs Y zR zC) y (W.registers Y sch zR zC hc y x) =
      W.groupedColumn Y sch zR zC hc y x.val := by
  rw [groupedColumn,coefficient_prepared,extract,dif_pos (W.labels_valid Y sch zR zC hc y x)]
  rfl

include hc in
def readRegisters : W.Drawn Y zR zC y :=
  ⟨W.registers Y sch zR zC hc y x,by rw [registers_entry];exact x.property⟩

private theorem liftMask_injective {L L' : YoungDiagram} {d d' : ℕ}
    (hl : L = L') (hd : d = d') : Function.Injective (Packet.liftMask hl hd) := by
  subst L' d'
  exact Function.injective_id

include hc in
theorem readRegisters_injective : Function.Injective (W.readRegisters Y sch zR zC hc y) := by
  intro a b h
  apply Subtype.ext
  have e : W.registers Y sch zR zC hc y a = W.registers Y sch zR zC hc y b :=
    congrArg Subtype.val h
  refine Slice.input_ext (W.place.signs Y) (W.thin Y) s (fun _ _ => rfl)
    ((W.labels_valid Y sch zR zC hc y a).1.trans (W.labels_valid Y sch zR zC hc y b).1.symm)
    (congrArg Prod.fst e) (congrArg (fun z => z.2.1) e) ?_
  have em : W.matchIndex Y sch zR zC hc a.val = W.matchIndex Y sch zR zC hc b.val :=
    congrArg (fun z => z.2.2.val.val) e
  exact liftMask_injective _ _ em

include hc in
/-- All supported triples, with no extra copy of an old word or
unmatched permutation kept as a spectator. -/
def registerEquiv : W.Matched Y sch zR zC hc y ≃ W.Drawn Y zR zC y :=
  Equiv.ofBijective _ (occupied_bijective
    ((W.groupedColumn_orthonormal Y sch zR zC hc y y).trans (if_pos rfl))
    (W.prepared_unit Y zR zC y) (W.readRegisters Y sch zR zC hc y)
    (W.readRegisters_injective Y sch zR zC hc y)
    (W.registers_entry Y sch zR zC hc y))

include hc in
theorem registerEquiv_weight (z : W.Drawn Y zR zC y) :
    W.coefficient Y sch zR zC hc ((W.registerEquiv Y sch zR zC hc y).symm z).val y =
      Inbound.prepared (W.contracted_signs Y zR zC) y z.val := by
  have h := W.registers_entry Y sch zR zC hc y ((W.registerEquiv Y sch zR zC hc y).symm z)
  have hz : W.registers Y sch zR zC hc y ((W.registerEquiv Y sch zR zC hc y).symm z) = z.val :=
    congrArg Subtype.val ((W.registerEquiv Y sch zR zC hc y).apply_symm_apply z)
  rw [hz] at h
  exact h.symm

include hc in
theorem registerEquiv_iff (z : W.Drawn Y zR zC y) :
    W.registerEquiv Y sch zR zC hc y x = z ↔
      rowIndex (g := W.place.active Y) x.val (W.thin Y) = z.val.1 ∧
      colIndex (g := W.place.active Y) x.val (W.thin Y) = z.val.2.1 ∧
      W.matchIndex Y sch zR zC hc x.val = z.val.2.2.val.val := by
  constructor
  · intro e
    subst z
    exact ⟨rfl,rfl,rfl⟩
  · rintro ⟨a,b,c⟩
    exact Subtype.ext (Prod.ext a (Prod.ext b (Subtype.ext (Subtype.ext c))))

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
