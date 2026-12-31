import Fourier.StaircaseCauchyPairJob

/-!
# Identification with the compressed orientation register

The natural rank order of the ordinary input columns agrees with
their order after adjoining the star. The last live column in that
larger order is the star, so it receives the zero bit returned on a
missing coordinate. All other padding has weight zero as well.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
open Port.Phase (oddBit)

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) {o : ℕ} {T : Table a}
    (offset : w.offset = (o:ℝ)) (fit : Fits R S a.d o) (h : Covers R S T)
    (v : Bool) (hd : 0 < a.d)

namespace Rows

theorem coordinate (T : Table a) (b : Bool) (j : Fin a.K) :
    input c w v T ∘ coord a (index a (b,j)) =
      Compact.table (Deck.geometry c w) b j.val := by
  funext i
  simp only [Function.comp_apply,coord,Equiv.symm_apply_apply,geo,Compact.signed,Compact.read]

theorem no_column (T : Table a) (j : Fin a.K) (absent : Fintype.card (window c).Y ≤ j.val) :
    (output a o hd).read (input c w v T) (index a (true,j)) = false := by
  apply gap
  change (input c w v T ∘ coord a (index a (true,j))) _ = _
  rw [coordinate,Compact.table,if_pos rfl,Compact.line_off _ _ absent]

theorem no_row (T : Table a) (j : Fin a.K) (absent : Fintype.card (window c).X ≤ j.val) :
    (output a o hd).read (input c w v T) (index a (false,j)) = false := by
  apply gap
  change (input c w v T ∘ coord a (index a (false,j))) _ = _
  rw [coordinate,Compact.table,if_neg (by decide),Compact.line_off _ _ absent]

theorem top_rank (i : WithTop (window c).Y) :
    Compact.rank i = WithTop.recTopCoe (Fintype.card (window c).Y) Compact.rank i := by
  letI : LinearOrder (Option (window c).Y) := (inferInstance : LinearOrder (WithTop (window c).Y))
  have t : Compact.Terminal (window c).Y :=
    Compact.terminal (fun _ _ h => WithTop.coe_lt_coe.mpr h) (fun _ => WithTop.coe_lt_top _)
  induction i using WithTop.recTopCoe with
  | top => exact t.last
  | coe i => exact t.ordinary i

include offset fit h in
theorem row_at (x : (window c).X) (j : Fin a.K) (r : Compact.rank x = j.val) :
    (output a o hd).read (input c w v T) (index a (false,j)) = oddBit (Port.feeOut c v x) := by
  rw [← row_sum c w offset fit h v x]
  apply charged c w v T hd fit h _ (w.x_fit x)
  rw [coordinate,Compact.table,if_neg (by decide),← r,Compact.line_at]
  rfl

include offset fit h in
theorem col_at (y : WithTop (window c).Y) (j : Fin a.K) (r : Compact.rank y = j.val) :
    (output a o hd).read (input c w v T) (index a (true,j)) = oddBit (Port.feeIn c v 0 y) := by
  rw [top_rank] at r
  induction y using WithTop.recTopCoe with
  | top =>
    change Fintype.card (window c).Y = j.val at r
    rw [no_column c w v hd T j r.le]
    cases v
    · change false = oddBit (beforeRow c (key c (colMap c (.inr ⊤))-1))
      rw [Port.Tail.star_cut]
      rfl
    · rfl
  | coe y =>
    change Compact.rank y = j.val at r
    rw [← col_sum c w offset fit h v y]
    apply charged c w v T hd fit h _ (w.y_fit y)
    rw [coordinate,Compact.table,if_pos rfl,← r,Compact.line_at]
    rfl

theorem tabulate {I : Type} [Fintype I] [LinearOrder I] (cost : I → ℕ)
    (b : Fin a.K → Bool) (cap : Fintype.card I ≤ a.K)
    (live : ∀ i : I, ∀ j : Fin a.K, Compact.rank i = j.val → b j = oddBit (cost i))
    (pad : ∀ j : Fin a.K, Fintype.card I ≤ j.val → b j = false) :
    b = Port.Phase.charges a.K cost := by
  funext j
  by_cases hj : j.val < Fintype.card I
  · obtain ⟨i,eq⟩ := Compact.rank_surjective (I := I) hj
    have e : j = (Antisym.rank i).castLE cap := Fin.ext eq.symm
    rw [live i j eq,e,Port.Phase.charges_at]
  · rw [pad j (by omega),Port.Phase.charges,dif_neg hj]

end Rows

include offset fit h in
theorem pair_ready :
    (pairJob a o hd).program.answer (pairJob a o hd).output (input c w v T) =
      Port.Phase.pair c v a := by
  have rows := Rows.tabulate (a := a) (Port.feeOut c v)
    (fun j => (Rows.output a o hd).read (input c w v T) (index a (false,j))) w.size
    (Rows.row_at c w offset fit h v hd) (Rows.no_row c w v hd T)
  have cols := Rows.tabulate (a := a) (Port.feeIn c v 0)
    (fun j => (Rows.output a o hd).read (input c w v T) (index a (true,j))) (input_cap c w)
    (Rows.col_at c w offset fit h v hd)
    (fun j off => Rows.no_column c w v hd T j (by
      change Fintype.card (Option (window c).Y) ≤ j.val at off
      rw [Fintype.card_option] at off
      omega))
  rw [pair_action,flag,rows,cols]
  rfl

end Cuts
end Fourier.Staircase.Cauchy
