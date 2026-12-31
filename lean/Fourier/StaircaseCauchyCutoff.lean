import Fourier.StaircaseCauchyPlateaus
import Fourier.StaircasePortIdentity

/-!
# Reading the row cut from a translated grid coordinate

An output at key k is exactly at S[k]+o-k. An ordinary input at
that key is strictly between the preceding row coordinate and the
current one. Neither kind of free key can split a constant run of
the two row functions. One inclusive scan therefore answers both.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cauchy.Cuts
open DiagramWindow Finset Port.Tail
open FiniteExterior

def Fits (R S : YoungDiagram) (d o : ℕ) : Prop :=
  R.card+S.card ≤ o ∧ S.card+o < 2^d

variable {R S : YoungDiagram} {a : Plan} {o d : ℕ} (c : Compatible R S)
    (w : (window c).Placement a) (offset : w.offset = (o:ℝ))
    (fit : Fits R S a.d o)

include offset fit in
theorem row_cut (x : (window c).X) : Break R S o (key c x.val) (w.x x) := by
  let k := key c x.val
  have inside : k ≤ o := (active_bound (key_active c x.val)).trans fit.1
  have row : w.x x = S.rowLen k + o - k := by
    apply Nat.cast_injective (R := ℝ)
    rw [w.x_at,x_content,offset,Nat.cast_sub (by omega),Nat.cast_add]
    unfold k
    ring
  constructor
  · intro j e
    have active := key_active c x.val
    rw [e,Active,← e] at active
    have neq : R.rowLen (key c x.val) ≠ S.rowLen (key c x.val) + 1 :=
      fun h => x.property ((marked_iff c true x.val).mpr ⟨_,h,rfl⟩)
    have := (c (key c x.val)).1
    omega
  · intro j _
    change _ ↔ k ≤ j
    rw [row]
    rcases le_or_gt k j with h|h
    · have := S.rowLen_anti _ _ h
      omega
    · have := S.rowLen_anti _ _ h.le
      omega

include offset fit in
theorem col_cut (y : (window c).Y) : Break R S o (key c y.val) (w.y y) := by
  let l := ordinaryRow c y
  let k := key c y.val
  have e : k = l+1 := ordinary_index c y
  have inside : k ≤ o := (active_bound (key_active c y.val)).trans fit.1
  have row : w.y y = R.rowLen l + o - k := by
    apply Nat.cast_injective (R := ℝ)
    rw [w.y_at,y_content,offset,Nat.cast_sub (by omega),Nat.cast_add]
    unfold k l
    ring
  have active : S.rowLen k < R.rowLen l := by
    have t := key_active c y.val
    rw [ordinary_index,Active] at t
    rw [e]
    exact t
  have ne : R.rowLen l ≠ S.rowLen l + 1 :=
    fun h => y.property.1 ((marked_iff c false y.val).mpr ⟨_,h,e⟩)
  have upper := (c l).1
  constructor
  · intro j hj
    change k = _ at hj
    right
    have eq : j = l := by omega
    rw [eq]
    change S.rowLen l ≠ S.rowLen k
    omega
  · intro j _
    change _ ↔ k ≤ j
    rw [row]
    rcases le_or_gt k j with h|h
    · have := S.rowLen_anti _ _ h
      omega
    · have := S.rowLen_anti j l (by omega)
      omega

variable {m : ℕ} {T : Fin m → Tile} (h : Covers R S T)

include h in
theorem at_max (f : Fits R S d o) : charges T false o (2^d-1) =
    Fintype.card (window c).Forced := by
  have b : Break R S o 0 (2^d-1) := by
    constructor
    · intro j e; omega
    · intro j _
      have := row_bound S j
      have := f.2
      omega
  rw [by_tiles h false b]
  change losses R S 0 = _
  have eq := balance c 0
  simpa [before_eq] using eq

include h offset fit in
theorem row_sum (v : Bool) (x : (window c).X) :
    (if v then charges T v o (w.x x) else charges T false o (2^a.d-1) - charges T v o (w.x x)) =
      Port.feeOut c v x := by
  rw [by_tiles h v (row_cut c w offset fit x)]
  cases v with
  | true => rfl
  | false =>
    change charges T false o (2^a.d-1) - losses R S (key c x.val) = beforeRow c (key c x.val)
    rw [at_max c h fit]
    have := balance c (key c x.val)
    omega

include h offset fit in
theorem col_sum (v : Bool) (y : (window c).Y) :
    (if v then charges T v o (w.y y) else charges T false o (2^a.d-1) - charges T v o (w.y y)) =
      Port.feeIn c v 0 ↑y := by
  rw [by_tiles h v (col_cut c w offset fit y)]
  cases v with
  | true => rfl
  | false =>
    change charges T false o (2^a.d-1) - losses R S (key c y.val) = beforeRow c (ordinaryRow c y)
    rw [at_max c h fit,← free c y]
    have := balance c (ordinaryRow c y)
    omega

theorem fits_grid {n b : ℕ} (p r : ℕ) (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n) :
    Fits R S (gridPlan n p r b).d (2*b) := by
  have h := grid_range (n := n) (p := p) (r := r) hn
  constructor <;> omega

end Fourier.Staircase.Cauchy.Cuts
