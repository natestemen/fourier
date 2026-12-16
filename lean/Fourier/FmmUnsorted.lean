import Fourier.FmmRawTape

/-!
# Canonical coordinate and charge input, including arbitrary placement

Only the input state and the theorem naming a point's sorted location
use node labels. The generated circuit is a function solely of the
public plan and is exactly the same for every live cardinality.
-/

namespace Fourier.Fmm.Shared.Raw
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h : ℕ} (S : Strict a X Y)

include S in
theorem node_capacity : Fintype.card (X ⊕ Y) ≤ 2^height a := by
  apply le_trans _ (capacity a).1
  rw [Fintype.card_sum]
  have := S.card
  have := S.cap
  omega

noncomputable def canonical : (X ⊕ Y) ↪ Fin (2^height a) :=
  (Fintype.equivFin _).toEmbedding.trans
    ⟨Fin.castLE (node_capacity S),fun _ _ e => Fin.ext (congrArg (fun i : Fin (2^height a) => i.val) e)⟩

variable (pos : (X ⊕ Y) ↪ Fin (2^h))

noncomputable def points : Fin (2^h) → ℕ :=
  Function.extend pos (Evaluator.point S.x S.y) (fun _ => 0)

noncomputable def charges : Fin (2^h) → ℤ :=
  Function.extend pos Evaluator.charge (fun _ => 0)

theorem point_active (i : X ⊕ Y) : points S pos (pos i) = Evaluator.point S.x S.y i :=
  pos.injective.extend_apply _ _ _

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem charge_active (i : X ⊕ Y) : charges pos (pos i) = Evaluator.charge i :=
  pos.injective.extend_apply _ _ _

theorem point_bound (i : Fin (2^h)) : points S pos i < 2^a.d := by
  by_cases e : i ∈ Set.range pos
  · obtain ⟨j,rfl⟩ := e
    rw [point_active]
    cases j with
    | inl j => exact S.x_grid j
    | inr j => exact S.y_grid j
  · rw [points,Function.extend_apply' _ _ _ e]
    positivity

noncomputable def entries (i : Fin (2^h)) : Bits (size a) :=
  pack a (points S pos i) (charges pos i)

noncomputable def input := initial a h (entries S pos)

noncomputable def back := route a h (input S pos)

noncomputable def location : (X ⊕ Y) ↪ Fin (2^h) :=
  pos.trans (back S pos).symm.toEmbedding

theorem moved (i : Fin (2^h)) :
    (sorted a h).bits (input S pos) i = entries S pos (back S pos i) :=
  sorted_at a h _ _

theorem moved_point (i : Fin (2^h)) :
    Frame.payload (coord a) ((sorted a h).bits (input S pos) i) =
      points S pos (back S pos i) := by
  rw [moved]
  exact pack_coord a (point_bound S pos _) _

noncomputable def ordered : Positions S h where
  point i := Frame.payload (coord a) ((sorted a h).bits (input S pos) i)
  charge i := if hi : i < 2^h then charges pos (back S pos ⟨i,hi⟩) else 0
  pos := location S pos
  active i := by
    rw [moved_point]
    change points S pos (back S pos ((back S pos).symm (pos i))) = _
    rw [Equiv.apply_symm_apply,point_active]
  sign i := by
    rw [dif_pos (Fin.isLt _)]
    change charges pos (back S pos ((back S pos).symm (pos i))) = _
    rw [Equiv.apply_symm_apply,charge_active]
  pad i hi := by
    rw [dif_pos i.isLt,Fin.eta]
    refine Function.extend_apply' _ _ _ ?_
    rintro ⟨j,e⟩
    exact hi ⟨j,(back S pos).symm_apply_eq.mpr e⟩
  grid _ _ := Compare.value_lt _
  sorted i j hij hj := Int.ofNat_le.mp (increasing a h (input S pos) i j hij hj)

theorem encodes : Input.Encodes (ordered S pos) (prepared a h) (input S pos) := by
  have hk := keep a h
  have ge := Frame.forward_ge (size a) a.d (Comparator.sort h id) 2
  refine ⟨(hk.use ge _ _).trans (seed_zero _ _ _),(hk.use ge _ _).trans (seed_one _ _ _),
    fun _ _ => rfl,?_⟩
  intro i hi
  change (Frame.payload (weight a) ((sorted a h).bits (input S pos) i):ℤ) ≡
    (if h' : i < 2^h then charges pos (back S pos ⟨i,h'⟩) else 0) [ZMOD 2^span a]
  rw [dif_pos hi,show (sorted a h).bits (input S pos) i = _ from moved S pos ⟨i,hi⟩]
  exact pack_weight _ _ _

/-- No header, sorting, arithmetic or lookup hypotheses are needed. -/
theorem exact (b : Band a.d) (r : Fin (a.p+1)) (i : X ⊕ Y) :
    signed a (Frame.block (m := Input.widthOut a h) (b := span a)
      ((prepared a h).answer h (input S pos)) (Input.index a h (b,r,location S pos i))) =
      Evaluator.moment S.x S.y a b (Evaluator.point S.x S.y i) r :=
  Input.answers_node (encodes S pos) b r i

end Fourier.Fmm.Shared.Raw
