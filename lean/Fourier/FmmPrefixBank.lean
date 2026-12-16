import Fourier.FmmRectWire

/-!
# A whole batch of partner-prefix queries for one public descriptor

One comparator network services all partner queries for this descriptor,
including repeated keys. The cost is linear in the number of slots times
the record width and the square of the address width. Empty records may
have arbitrary keys and carry zero mass.
-/

namespace Fourier.Fmm.Rect
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare
variable {n k h d b m : ℕ}

structure Bank (n k h d b : ℕ) extends Gather.Bank n k h (d+1) b where
  future : Fin (2^h) → Word (d+1) (n+k)

def clip (r : ℕ) (z : Fin n) (v : Word m n) : Word m n :=
  fun i => if r ≤ i.val then v i else z

theorem clip_correct (r : ℕ) (P : Program n k) (x : Bits n) (z : Fin (n+k))
    (hz : P.values x z = false) (v : Word m (n+k)) :
    P.values x ∘ clip r z v = high r (P.values x ∘ v) := by
  funext j
  simp [clip,high,apply_ite (P.values x),hz]

theorem join_bits (f : Fin n → Bool) (a : Word m n) (b : Word k n) :
    f ∘ Fin.append a b = Fin.append (f ∘ a) (f ∘ b) := by
  funext i
  cases i using Fin.addCases <;> simp

namespace Bank
variable (B : Bank n k h d b) (side : Bool) (t : Tag d) (r : ℕ)

def tagSide (side : Bool) (h i : ℕ) := if i < 2^h then side else !side

def label (i : ℕ) : Word (d+1) (n+k) :=
  if e : i < 2^h then B.source ⟨i,e⟩
  else if f : i-2^h < 2^h then B.request ⟨i-2^h,f⟩ else fun _ => B.z

def batch : Arithmetic.Batch (Fin (d+4+1)) n k where
  endAt _ l := stop t l
  ge _ l := stop_ge t l
  make i _ le P :=
    atom P (lift le B.z) (lift le B.one) (lift le ∘ B.label i) (tagSide side h i) t
  keeps _ _ _ _ := atom_keeps _ _ _ _ _ _

def headers := (B.batch side t).compile B.tape B.z (2^(h+1))

def headAt (i : Fin (2^(h+1))) := fun j => (B.headers side t).output (i.val,j)

theorem extend : Keeps B.tape (B.headers side t).tape :=
  Batch.compile_keeps _ _ _ _

theorem head_correct (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^(h+1))) :
    (B.headers side t).tape.values x ∘ B.headAt side t i =
      key (tagSide side h i) t (B.tape.values x ∘ B.label i) := by
  let spec := fun (i : ℕ) (u : Bits (d+4+1)) =>
    u = key (tagSide side h i) t (B.tape.values x ∘ B.label i)
  refine (B.batch side t).compile_correct B.tape B.z x spec ?_ _ i.isLt
  intro j _ l le Q keep
  have e : Q.values x ∘ (lift le ∘ B.label j) = B.tape.values x ∘ B.label j :=
    funext fun u => keep.use le x _
  exact (atom_correct Q (lift le B.z) (lift le B.one) (lift le ∘ B.label j) _ t x
    ((keep.use le x _).trans hz) ((keep.use le x _).trans ho)).trans (congrArg (key _ t) e)

def bank : Gather.Bank n ((B.batch side t).size (2^(h+1))) h (d+4+1+(d+1)) b :=
  let e := (B.batch side t).size_ge (2^(h+1))
  ⟨(B.headers side t).tape,lift e B.z,lift e B.one,
   fun i => Fin.append (B.headAt side t (Gather.src i)) (lift e ∘ clip r B.z (B.source i)),
   fun i => lift e ∘ B.val i,
   fun i => Fin.append (B.headAt side t (Gather.ask i)) (lift e ∘ clip r B.z (B.future i))⟩

def last := Gather.Bank.last h (d+4+1+(d+1)) b ((B.batch side t).size (2^(h+1)))

def result : Arithmetic.Frame n (B.last side t) b := (B.bank side t r).result

theorem keeps : Keeps B.tape (B.result side t r).tape :=
  (B.extend side t).trans (B.bank side t r).keeps ((B.batch side t).size_ge _)

theorem ge : k ≤ B.last side t :=
  ((B.batch side t).size_ge _).trans (Gather.Bank.ge _ _ _ _)

def price (h d b : ℕ) := 2^(h+1)*(11*(d+4)) + 50*2^h*(h+1)^2*(d+4+1+(d+1)+b+1)

theorem cost : B.last side t ≤ k + price h d b := by
  rw [price,←add_assoc]
  exact (Gather.Bank.price _ _ _ _).trans (Nat.add_le_add_right
    ((B.batch side t).size_le (fun _ _ => stop_price t)) _)

def total (x : Bits n) (i : Fin (2^h)) :=
  ∑ j : Fin (2^h), if
      key side t (B.tape.values x ∘ B.source j) = key (!side) t (B.tape.values x ∘ B.request i)
      ∧ high r (B.tape.values x ∘ B.source j) = high r (B.tape.values x ∘ B.future i)
    then read B.tape (B.val j) x else 0

theorem query (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) :
    (B.result side t r).number x (Gather.ask i) = B.total side t r x i % 2^b := by
  let Q := B.bank side t r
  let e := (B.batch side t).size_ge (2^(h+1))
  have keep := B.extend side t
  have extra (v : Word (d+1) (n+k)) :
      Q.tape.values x ∘ (lift e ∘ clip r B.z v) = high r (B.tape.values x ∘ v) :=
    Eq.trans (funext fun j => keep.use e x _) (clip_correct r B.tape x _ hz v)
  have ks (j : Fin (2^h)) :
      Q.tape.values x ∘ B.headAt side t (Gather.src j) =
        key side t (B.tape.values x ∘ B.source j) := by
    simpa [tagSide,label,Gather.src] using B.head_correct side t x hz ho (Gather.src j)
  have kt : Q.tape.values x ∘ B.headAt side t (Gather.ask i) =
      key (!side) t (B.tape.values x ∘ B.request i) := by
    simpa [tagSide,label,Gather.ask] using B.head_correct side t x hz ho (Gather.ask i)
  refine (Q.query x ((keep.use e x _).trans hz) ((keep.use e x _).trans ho) i).trans
    (congrArg (· % 2^b) ?_)
  apply Finset.sum_congr rfl
  intro j _
  have step (u : Fin (2^(h+1))) (v : Word (d+1) (n+k)) :
      Q.tape.values x ∘ Fin.append (B.headAt side t u) (lift e ∘ clip r B.z v) =
        Fin.append (Q.tape.values x ∘ B.headAt side t u) (high r (B.tape.values x ∘ v)) :=
    (join_bits _ _ _).trans (by rw [extra])
  have es : Q.tape.values x ∘ Q.source j =
      Fin.append (key side t (B.tape.values x ∘ B.source j))
        (high r (B.tape.values x ∘ B.source j)) :=
    (step _ _).trans (by rw [ks])
  have et : Q.tape.values x ∘ Q.request i =
      Fin.append (key (!side) t (B.tape.values x ∘ B.request i))
        (high r (B.tape.values x ∘ B.future i)) :=
    (step _ _).trans (by rw [kt])
  have ev : read Q.tape (Q.val j) x = read B.tape (B.val j) x := keep.read e x _
  simp only [es,et,joined,ev]

end Bank
end Fourier.Fmm.Rect
