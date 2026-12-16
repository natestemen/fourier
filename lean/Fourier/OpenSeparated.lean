import Fourier.OpenCompression
import Fourier.OpenCharacters
import Fourier.SingletonRunRanks

/-!
# Input compression by independent old-words and signed shuffles

On a thin incoming subdivision and a grouped outgoing one, even the
relative Young action drops out. There is just an old row coefficient,
an old column coefficient and the scalar signed matching shuffle. Both
arbitrary endpoint fills are copied. This applies at every actual window.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Packet
open Strip
variable {L R L' R' K D : YoungDiagram} {d d' : ℕ}
  (u : Packet L R K d) (v : Packet L R D d) (s : Orientation)

def factors := if e : D = K then u.separated (e ▸ v) s (reference K) else 0

theorem compare_factors (dense : u.Dense) (signed : v.Signed s) :
    u.compare v = u.factors v s := by
  by_cases h : D = K
  · subst D
    rw [compare,dif_pos rfl,factors,dif_pos rfl]
    exact direct_signed _ _ _ _ dense signed
  simp [compare,factors,h]

theorem Dense.transport {u : Packet L R K d} (h : u.Dense)
    (hl : L = L') (hr : R = R') (hd : d = d') : (u.transport hl hr hd).Dense := by
  subst L' R' d';exact h

end Fourier.RectangleSchedule.Geometry.Packet

namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Geometry Geometry.Inbound Strip Edge
variable {g h : Geometry} {r q r' q' : ℕ}
  (s : g.Opposite r q) (t : h.Opposite r' q') (hl : g.left = h.left)
  (hr : g.right = h.right) (top : h.rank q' = g.rank q) (d : Orientation)

def byShuffles (x : g.OpenInput r q) (y : h.OpenInput r' q') :=
  conj (((data s x).transport hl hr (rest_eq (baseEq hl) top)).factors (data t y) d)

theorem direct_byShuffles (thin : ∀ i < q, g.capacity (col i) ≤ 1)
    (uniform : ∀ i < q', h.sign (col i) = d) (x : g.OpenInput r q) (y : h.OpenInput r' q') :
    directInput s t hl hr top x y = byShuffles s t hl hr top d x y := by
  rw [directInput,byShuffles,Packet.compare_factors _ _ _
    ((dense s x thin).transport _ _ _) (data_signed t y d uniform)]

theorem compressInput_shuffles (thin : ∀ i < q, g.capacity (col i) ≤ 1)
    (uniform : ∀ i < q', h.sign (col i) = d) (v : g.Ends × g.OpenInput r q → ℂ)
    (b : h.Ends) (y : h.OpenInput r' q') :
    compressInput s t (baseEq hl) top v (b,y) =
      ∑ a : g.Ends, ∑ x, v (a,x) *
        (if Packet.ends hl hr a = b then byShuffles s t hl hr top d x y else 0) := by
  rw [compressInput_sum s t hl hr top]
  simp_rw [direct_byShuffles s t hl hr top d thin uniform]

end Fourier.RectangleSchedule.UnitGrid.Slice

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}

variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)


include hc in
theorem compress_window
    (v : (W.place.active Y).Ends × (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ)
    (a : (W.place.active Y).Ends)
    (y : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true)) :
    Slice.compressInput (W.place.signs Y) (W.contracted_signs Y zR zC) rfl
      (W.contracted_top Y zR zC sch hc) v (a,y) =
      ∑ x, v (a,x) *
        Slice.byShuffles (W.place.signs Y) (W.contracted_signs Y zR zC) rfl rfl
          (W.contracted_top Y zR zC sch hc) (W.orient true) x y := by
  have eq := Slice.compressInput_shuffles (W.place.signs Y) (W.contracted_signs Y zR zC)
    rfl rfl (W.contracted_top Y zR zC sch hc) (W.orient true)
    (fun _ _ => W.thin Y _) (fun _ _ => rfl) v a y
  refine eq.trans ?_
  rw [Fintype.sum_eq_single a]
  · exact Finset.sum_congr rfl fun _ _ => by exact congrArg (_ * ·) (if_pos rfl)
  · intro a' ne
    exact Finset.sum_eq_zero fun _ _ => by erw [if_neg ne,mul_zero]

include hc in
def localCompress :
    ((W.place.active Y).OpenInput W.rowsN W.colsN → ℂ) →ₗ[ℂ]
      ((W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ) where
  toFun f y := ∑ x, f x * Slice.byShuffles (W.place.signs Y) (W.contracted_signs Y zR zC)
    rfl rfl (W.contracted_top Y zR zC sch hc) (W.orient true) x y
  map_add' u v := by funext y;simp [add_mul,Finset.sum_add_distrib]
  map_smul' c u := by funext y;simp [Finset.mul_sum,mul_assoc]

include hc in
theorem compress_pinned (a : (W.place.active Y).Ends)
    (f : (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ) :
    Slice.compressInput (W.place.signs Y) (W.contracted_signs Y zR zC) rfl
      (W.contracted_top Y zR zC sch hc) (Slice.pin a f) =
      Slice.pin a (W.localCompress Y sch zR zC hc f) := by
  funext b
  obtain ⟨c,y⟩ := b
  rw [compress_window W Y sch zR zC hc]
  simp [Slice.pin,localCompress]

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
