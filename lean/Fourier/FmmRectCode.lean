import Fourier.FmmLookupKeys
import Fourier.FmmTreeSites
import Fourier.BooleanGather

/-!
# Prefix lookup keys for both launch directions

A live label is a d-bit coordinate and a star bit. The latter is one
only on the distinguished star. A descriptor is represented as equality
of two keys, even for near offsets and the star. The retained high bits
of the partner word can simply be concatenated to either key.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior

namespace Rect
variable {d : ℕ}

def code (d : ℕ) (x : ℕ) (star : Bool) : Bits (d+1) :=
  Fin.snoc (α := fun _ => Bool) (Digit.binary d x) star

theorem code_low (x : ℕ) (s : Bool) : code d x s ∘ Fin.castSucc = Digit.binary d x := by
  funext i
  simp [code]

theorem code_eq {x y : ℕ} (hx : x < 2^d) (hy : y < 2^d) {s t : Bool} :
    code d x s = code d y t ↔ x = y ∧ s = t := by
  constructor
  · intro e
    have h := congrArg (fun v : Bits (d+1) => Compare.value (v ∘ Fin.castSucc)) e
    have l := congrFun e (Fin.last d)
    simp only [code_low,Digit.binary_value _ _ hx,Digit.binary_value _ _ hy] at h
    exact ⟨h,by simpa [code] using l⟩
  · rintro ⟨rfl,rfl⟩; rfl

def address (d : ℕ) (v : Option ℕ) := code d (v.getD 0) v.isNone

def rowKey : Tag d → ℕ → ℕ
  | none,_ => 0
  | some (.inl t),x => x + t.toNat
  | some (.inr b),x => b.requestKey x

def colKey : Tag d → ℕ → ℕ
  | none,_ => 0
  | some (.inl t),y => y + (!t).toNat
  | some (.inr b),y => b.sourceKey y

theorem rowCap (t : Tag d) {x : ℕ} (hx : x < 2^d) : rowKey t x < 2^(d+4) := by
  rcases t with _|(u|b)
  · rw [rowKey]; positivity
  · rw [rowKey,pow_add]; cases u <;> simp <;> omega
  · exact (b.key_bound hx).2

theorem colCap (t : Tag d) {x : ℕ} (hx : x < 2^d) : colKey t x < 2^(d+4) := by
  rcases t with _|(u|b)
  · rw [colKey]; positivity
  · rw [colKey,pow_add]; cases u <;> simp <;> omega
  · exact (b.key_bound hx).1

def row (t : Tag d) (x : ℕ) : Bits (d+4+1) := code _ (rowKey t x) t.isNone

def col (t : Tag d) (y : Option ℕ) : Bits (d+4+1) :=
  code _ (colKey t (y.getD 0)) y.isNone

theorem equal (t : Tag d) {x : ℕ} {y : Option ℕ}
    (hx : x < 2^d) (hy : y.getD 0 < 2^d) :
    row t x = col t y ↔ Tag.Link t x y := by
  rw [row,col,code_eq (rowCap t hx) (colCap t hy)]
  rcases t with _|(u|b) <;> cases y <;> simp [rowKey,colKey,Tag.Link]
  · cases u <;> simp [Near,eq_comm]
  · rw [eq_comm,Band.match_iff]

def high {m : ℕ} (r : ℕ) (x : Bits m) : Bits m :=
  fun j => if r ≤ j.val then x j else false

theorem high_eq {m : ℕ} (r : ℕ) (x y : Bits m) :
    high r x = high r y ↔ ∀ j : Fin m, r ≤ j.val → x j = y j := by
  constructor
  · intro h j hj; simpa [high,hj] using congrFun h j
  · intro h; funext j; unfold high; split
    · exact h _ ‹_›
    · rfl

theorem joined {m u : ℕ} (x y : Bits m) (a b : Bits u) :
    Fin.append x a = Fin.append y b ↔ x = y ∧ a = b := by
  constructor
  · intro h
    exact ⟨funext (fun j => by simpa using congrFun h (j.castAdd u)),
      funext (fun j => by simpa using congrFun h (Fin.natAdd m j))⟩
  · rintro ⟨rfl,rfl⟩; rfl

end Rect

noncomputable section
namespace Strict
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

def rowLabel : X ↪ Bits (a.d+1) :=
  ⟨fun i => Rect.address a.d (some (S.x i)),fun i j h =>
    S.x_inj ((Rect.code_eq (S.x_grid i) (S.x_grid j) (s := false) (t := false)).mp h).1⟩

theorem column_grid (j : Option Y) : (S.geom.y j).getD 0 < 2^a.d := by
  cases j with
  | none => exact pow_pos (by decide) _
  | some i => exact S.y_grid i

def colLabel : Option Y ↪ Bits (a.d+1) where
  toFun j := Rect.address a.d (S.geom.y j)
  inj' i j h := by
    obtain ⟨e,q⟩ := (Rect.code_eq (S.column_grid i) (S.column_grid j)
      (s := (S.geom.y i).isNone) (t := (S.geom.y j).isNone)).mp h
    cases i <;> cases j <;> try contradiction
    · rfl
    · exact congrArg some (S.y_inj e)

theorem rect_equal (t : Tag a.d) (i : X) (j : Option Y) :
    Rect.row t (S.x i) = Rect.col t (S.geom.y j) ↔ S.geom.linked t i j :=
  Rect.equal t (S.x_grid i) (S.column_grid j)

end Strict
end
end Fourier.Fmm
