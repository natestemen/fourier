import Fourier.StaircaseActiveAxes

/-!
# Classical array operations used by the exchange compiler

A batch has fixed public dimensions. The input label can range over
an arbitrary family, so one Boolean job must work on its entire image.
The cost attached to every operation is a number of equal-sized blocks
of Boolean instructions. Composition adds these counts.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Port.Join RectangleSchedule.UnitGrid.Chunks

/-- A size certificate for one actual straight-line Boolean program. -/
structure Task (u : ℕ) {α : Type} {n k : ℕ} (x : α → Bits n) (y : α → Bits k) where
  price : ℕ
  bound : ∃ j : Boolean.Job n k, j.size ≤ price*u ∧ ∀ a, answer j (x a) = y a

namespace Task
variable {u n k l t : ℕ} {α : Type} {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}

def identity (u : ℕ) (x : α → Bits n) : Task u x x :=
  ⟨0,⟨⟨0,.nil,id⟩,Nat.zero_le _,fun _ => rfl⟩⟩

def map (A : Task u x y) (z : α → Bits k) (e : ∀ a, y a = z a) : Task u x z :=
  ⟨A.price,by
    obtain ⟨j,p,f⟩ := A.bound
    exact ⟨j,p,fun a => (f a).trans (e a)⟩⟩

def select (A : Task u x y) (f : Fin l → Fin k) : Task u x (fun a => y a ∘ f) :=
  ⟨A.price,by
    obtain ⟨j,p,h⟩ := A.bound
    exact ⟨⟨_,j.program,j.output ∘ f⟩,p,fun a => congrArg (· ∘ f) (h a)⟩⟩

def append (A : Task u x y) (B : Task u x z) :
    Task u x (fun a => Fin.append (y a) (z a)) :=
  ⟨A.price+B.price,by
    obtain ⟨j,p,h⟩ := A.bound
    obtain ⟨v,q,e⟩ := B.bound
    let g := connect v (fun i : Fin n => Fin.natAdd k i)
    refine ⟨joint j g,?_,fun a => ?_⟩
    · change j.size+g.size ≤ _
      rw [Nat.add_mul,show g.size = v.size from connect_count _ _]
      exact Nat.add_le_add p q
    · rw [joint_answer,h]
      unfold g
      rw [connect_read]
      have r : Fin.append (y a) (x a) ∘ (fun i : Fin n => Fin.natAdd k i) = x a :=
        funext (Fin.append_right _ _)
      rw [r,e]⟩

def follow (A : Task u x y) (B : Task u y z) : Task u x z :=
  ⟨A.price+B.price,by
    obtain ⟨j,p,h⟩ := A.bound
    obtain ⟨v,q,e⟩ := B.bound
    let g := Port.Join.extend j.program j.output v.program
    refine ⟨⟨_,g.tape,g.output ∘ v.output⟩,?_,fun a => ?_⟩
    · rw [Nat.add_mul]
      exact Nat.add_le_add p q
    · change g.bits (x a) ∘ v.output = _
      rw [show g.bits (x a) = v.program.values (answer j (x a)) from
        Port.Join.evaluate j.program j.output v.program (x a),h]
      exact e a⟩

def fixed (p : ℕ) (h : ∃ j : Boolean.Job n k, j.size ≤ p*u ∧ ∀ a, answer j (x a) = y a) :
    Task u x y := ⟨p,h⟩

end Task

def pack (w : ℕ) {k : ℕ} (x : Fin k → ℕ) :=
  Binary.fields fun i => Digit.binary w (x i)

def Fits (w : ℕ) {k : ℕ} (x : Fin k → ℕ) := ∀ i, x i < 2^w

/-- Scalar integer expressions. Evaluation takes place before truncation. -/
inductive Formula where
  | left | right | third | fourth | fifth | zero | one
  | plus (a b : Formula)
  | minus (a b : Formula)
  | choose (a b yes no : Formula)

namespace Formula

def weight : Formula → ℕ
  | .plus a b | .minus a b => a.weight+b.weight+1
  | .choose a b t f => a.weight+b.weight+t.weight+f.weight+1
  | _ => 1

def value (x y z u v : ℕ) : Formula → ℕ
  | .left => x
  | .right => y
  | .third => z
  | .fourth => u
  | .fifth => v
  | .zero => 0
  | .one => 1
  | .plus a b => value x y z u v a + value x y z u v b
  | .minus a b => value x y z u v a - value x y z u v b
  | .choose a b t f => if value x y z u v a < value x y z u v b then
      value x y z u v t else value x y z u v f

end Formula

def combine {n : ℕ} (w : ℕ) (x y z t v : Fin n → ℕ) :=
  Fin.append (pack w x) (Fin.append (pack w y) (Fin.append (pack w z)
    (Fin.append (pack w t) (pack w v))))

def single {α : Type} {n k : ℕ} (u : ℕ) (x : α → Bits n) (y : α → Bits k) :=
  ∃ j : Boolean.Job n k, j.size ≤ u ∧ ∀ a, answer j (x a) = y a

def aggregate (above : Bool) {n : ℕ} (keys values : Fin n → ℕ) (q : ℕ) :=
  ∑ i, if (if above then q < keys i else q = keys i) then values i else 0

/-- Generic arithmetic and sorting routines, parameterized by a maximum
number of records, bit precision, and Boolean instruction allowance.
Each operation has the same input and output dimensions across a run.
The aggregate is a batch of equal-key sums or strict suffix sums.
Compaction and the dot product have one ignored reference wire so
that empty inputs can produce a nonempty constant output. -/
structure Library (cap w u : ℕ) : Prop where
  literal : ∀ {n k : ℕ}, 0 < n → ∀ (f : Fin k → Fin n ⊕ Bool),
    single u (fun a : Bits n => a) (fun a i => (f i).elim a id)
  arithmetic : ∀ {n : ℕ}, n ≤ cap → ∀ F : Formula, F.weight ≤ 128 →
    ∃ j : Boolean.Job (n*w+(n*w+(n*w+(n*w+n*w)))) (n*w), j.size ≤ u ∧
      ∀ x y z t v : Fin n → ℕ, Fits w x → Fits w y → Fits w z → Fits w t → Fits w v →
      answer j (combine w x y z t v) =
        pack w (fun i => F.value (x i) (y i) (z i) (t i) (v i))
  compact : ∀ {n k : ℕ}, n ≤ cap → k ≤ cap →
    ∃ j : Boolean.Job (n*w+1) (k*w), j.size ≤ u ∧ ∀ x : Fin n → ℕ, Fits w x →
      ∀ y : Fin k → ℕ, Compacts x y → ∀ b : Bits 1,
        answer j (Fin.append (pack w x) b) = pack w y
  scan : ∀ {n k : ℕ}, n ≤ cap → k ≤ cap → ∀ above : Bool,
    ∃ j : Boolean.Job (n*w+(n*w+k*w)) (k*w), j.size ≤ u ∧
      ∀ x y : Fin n → ℕ, ∀ z : Fin k → ℕ, Fits w x → Fits w y → Fits w z →
        answer j (Fin.append (pack w x) (Fin.append (pack w y) (pack w z))) =
          pack w (fun i => aggregate above x y (z i))
  dot : ∀ {n : ℕ}, n ≤ cap →
    ∃ j : Boolean.Job (n*w+n*w+1) w, j.size ≤ u ∧ ∀ x y : Fin n → ℕ,
      Fits w x → Fits w y → ∀ b : Bits 1,
      answer j (Fin.append (Fin.append (pack w x) (pack w y)) b) =
        Digit.binary w (∑ i, x i * y i)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
