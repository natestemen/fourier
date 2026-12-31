import Fourier.StaircaseMeetingAdapter
import Fourier.StaircaseProfileField
import Fourier.StaircasePortConvert

/-!
# Compiling the local pair at the processor's own address

The incident edge packets occupy the final slots of the old format.
Moving only the cached shape to the right end of the first register
makes the whole old format contiguous. A pair of Boolean oracles
then produces the processor label and cleans the old format.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Boolean Profile.Wire Exterior.Batch

namespace LocalWord

variable {m n k t w p : ℕ}

def padded (fit : t ≤ m) : Field t m where
  code := Source.pad fit
  loc := Source.wires fit
  atLoc := Source.pad_wire fit
  elsewhere _ i off := by
    have le : t ≤ i.val := le_of_not_gt fun h => off ⟨⟨_,h⟩,rfl⟩
    rw [Source.pad_outside _ _ _ le,Source.pad_outside _ _ _ le]

theorem padded_cost (h : t ≤ m) : (padded h).cost = 0 := by
  have e : Source.pad h (blank _) = blank m := by
    funext i
    simp only [Source.pad,blank]
    split <;> rfl
  change ones (Source.pad h (blank _)) = 0
  rw [e,ones_blank]

theorem flatten (l : n ≤ k) (h : k ≤ m) (x : Bits n) :
    Source.pad h (Source.pad l x) = Source.pad (l.trans h) x := by
  funext i
  simp only [Source.pad]
  split
  · rfl
  · rw [dif_neg (by omega)]

theorem pad_tail (x : Bits n) (k : ℕ) (e : n ≤ n+k) :
    Source.pad e x = Fin.append x (fun _ => false) := by
  funext i
  cases i using Fin.addCases with
  | left i => rw [Fin.append_left];exact Source.pad_wire _ _ _
  | right i => rw [Fin.append_right];exact Source.pad_outside _ _ _ (by simp)

theorem oneFits (a : FiniteExterior.Plan) :
    Cauchy.Cuts.Runs.one a ≤ Port.HandOff.count a :=
  ((Nat.le_add_right _ _).trans (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _)

theorem cached {a : FiniteExterior.Plan} (h : Port.HandOff.count a ≤ m)
    (x : Bits (Cauchy.Cuts.Runs.one a)) :
    resident h x = Source.pad ((oneFits a).trans h) x := by
  rw [resident,← flatten (oneFits a) h]
  apply congrArg
  unfold cold Port.HandOff.pair
  rw [← pad_tail _ _ (Nat.le_add_right _ _),← pad_tail _ _ (Nat.le_add_right _ _),
    ← pad_tail _ _ (Nat.le_add_right _ _),flatten,flatten]

variable (p k : ℕ)

def fit (t w : ℕ) : p+k+(t+w) ≤ p+k+t+w := (Nat.add_assoc _ _ _).symm.le

theorem initial (x : Bits t) (y : Bits w) :
    Source.pad (fit p k t w) (layout k (fun _ : Fin p => false) (Fin.append x y)) =
    Fin.append (Fin.append (fun _ : Fin (p+k) => false) x) y := by
  funext i
  have e : i.val < p+k+(t+w) := by omega
  simp only [Source.pad,dif_pos e]
  cases i using Fin.addCases with
  | left i =>
    rw [Fin.append_left]
    cases i using Fin.addCases with
    | left j =>
      rw [Fin.append_left,layout]
      simp only [Fin.val_castAdd,dif_neg (not_le.mpr j.isLt)]
      split <;> rfl
    | right j =>
      rw [Fin.append_right]
      exact (layout_output _ _ (j.castAdd _)).trans (Fin.append_left _ _ _)
  | right j =>
    rw [Fin.append_right]
    have eq : (⟨_,e⟩ : Fin (p+k+(t+w))) =
        ⟨p+k+(Fin.natAdd t j).val,by simp⟩ := by ext;simp;omega
    rw [eq,layout_output,Fin.append_right]

theorem final (x : Bits p) :
    Source.pad (fit p k t w) (layout k x (fun _ => false)) =
      Fin.append (Source.pad (show p ≤ p+k+t by omega) x) (fun _ => false) := by
  funext i
  have e : i.val < p+k+(t+w) := by omega
  simp only [Source.pad,dif_pos e]
  cases i using Fin.addCases with
  | left j =>
    rw [Fin.append_left,Source.pad,layout]
    simp only [Fin.val_castAdd]
    split
    · rfl
    split <;> rfl
  | right j =>
    rw [Fin.append_right,layout]
    simp only [Fin.val_natAdd,dif_neg (by omega : ¬p+k+t+j.val < p)]
    split <;> rfl


variable {p k}

theorem compile {α : Type} {X : α → Bits t} {Y : α → Bits w} {Z : α → Bits p}
    (old : t ≤ m) (new : p ≤ m) (room : p+k+t ≤ m)
    (doIt : CanWrite k 1 (fun z => Fin.append (X z) (Y z)) Z)
    (undo : CanWrite k 1 Z (fun z => Fin.append (X z) (Y z))) :
    ∃ C : Circuit (m+w), C.length ≤ 60*k+p+4*t+w ∧ ∀ z,
      eval C (ket (Fin.append (Source.pad old (X z)) (Y z))) =
        ket (Fin.append (Source.pad new (Z z)) (fun _ => false)) := by
  obtain ⟨K,le,rfl⟩ : ∃ K, k ≤ K ∧ m = p+K+t := ⟨m-p-t,by omega,by omega⟩
  obtain ⟨A,pa,ha⟩ := doIt
  obtain ⟨B,pb,hb⟩ := undo
  rw [one_mul] at pa pb
  let P := padded old
  let Q := (Field.identity t).pre (blank (p+K))
  let U := Port.Convert.circuit A B (pa.trans le) (pb.trans le)
  refine ⟨place (Cauchy.Control.front _ w) (P.word Q) ++ place (Source.wires (fit p K t w)) U,?_,?_⟩
  · have v := P.length Q
    rw [show P.cost = 0 from padded_cost old,show Q.cost = 0 by simp [Q]] at v
    have u : U.length ≤ 30*A.size+p+(30*B.size+(t+w)) := Port.Convert.gates _ _ _ _
    rw [List.length_append,place_length,place_length]
    omega
  · intro z
    have g := Port.Convert.clean A B (pa.trans le) (pb.trans le)
      (Fin.append (X z) (Y z)) (Z z) (ha z) (hb z)
    have eq := Source.run (fit p K t w) U
      (ket (layout K (fun _ : Fin p => false) (Fin.append (X z) (Y z))))
    unfold U at eq
    rw [g] at eq
    simp only [ket,Source.embed_basis,initial,final] at eq
    rw [eval_append]
    exact (congrArg (eval (place (Source.wires (fit p K t w)) U))
      (Port.Phase.side _ (Y z) _ _ (P.acts Q (X z)))).trans eq

end LocalWord
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
