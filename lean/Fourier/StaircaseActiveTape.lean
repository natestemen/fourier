import Fourier.StaircaseActiveBatch

/-!
# Certified batch operations on a shared input

The operations below use only the given integer and sorting library.
All intermediate arrays used as operands are certified to fit in the
working precision. The common job is constructed before uncomputation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Port.Join RectangleSchedule.UnitGrid.Chunks

variable {α : Type} {n l k r cap w u : ℕ}

/-- Every bit is either a literal or a fixed reference. -/
def Wires (x : α → Bits n) (y : α → Bits k) :=
  ∀ i, (∃ j, ∀ a, y a i = x a j) ∨ ∃ b, ∀ a, y a i = b

def Task.rewire {x : α → Bits n} {y : α → Bits k} (A : Task u x y) (B : Library cap w u)
    (pos : 0 < k) (z : α → Bits l) (e : Wires y z) : Task u x z :=
  ⟨A.price+1,by
    have choose (i : Fin l) : ∃ f : Fin k ⊕ Bool, ∀ a, z a i = f.elim (y a) id := by
      rcases e i with ⟨j,h⟩|⟨b,h⟩
      · exact ⟨.inl j,h⟩
      · exact ⟨.inr b,h⟩
    choose f hf using choose
    obtain ⟨j,b,ok⟩ := B.literal pos f
    let next : Task u y z := ⟨1,⟨j,by simpa using b,fun a => (ok _).trans
      (funext fun i => (hf i a).symm)⟩⟩
    obtain ⟨j',p,h⟩ := (A.follow next).bound
    exact ⟨j',p,h⟩⟩

structure Input (α : Type) where
  n : ℕ
  width : ℕ
  cap : ℕ
  unit : ℕ
  data : α → Bits n
  pos : 0 < n
  big : 0 < width
  lib : Library cap width unit

namespace Input
variable {X : Input α}

abbrev Emits (X : Input α) (y : α → Bits k) := Task X.unit X.data y

def wire (X : Input α) (y : α → Bits k) (e : Wires X.data y) : X.Emits y :=
  (Task.identity X.unit X.data).rewire X.lib X.pos y e

structure Has (X : Input α) (v : α → Fin k → ℕ) where
  work : X.Emits (fun a => pack X.width (v a))
  fit : ∀ a, Fits X.width (v a)
  short : k ≤ X.cap

def fixed (X : Input α) (v : Fin k → ℕ) (short : k ≤ X.cap) (fit : Fits X.width v) :
    X.Has (fun _ => v) :=
  ⟨X.wire _ (fun _ => .inr ⟨_,fun _ => rfl⟩),fun _ => fit,short⟩

def zeros (X : Input α) (short : k ≤ X.cap) : X.Has (fun _ => fun _ : Fin k => 0) :=
  X.fixed _ short (fun _ => Nat.two_pow_pos _)

def seed (X : Input α) :=
  (Task.identity X.unit X.data).select (fun _ : Fin 1 => ⟨0,X.pos⟩)

def withRef {v : α → Bits k} (A : X.Emits v) :
    X.Emits (fun a => Fin.append (v a) (fun _ : Fin 1 => X.data a ⟨0,X.pos⟩)) :=
  ⟨A.price,(A.append X.seed).bound⟩

namespace Has
variable {v y z t s : α → Fin k → ℕ} {q : α → Fin l → ℕ}

def price (A : X.Has v) := A.work.price

def change (A : X.Has v) (y : α → Fin k → ℕ) (eq : ∀ a i, v a i = y a i) :
    X.Has y :=
  ⟨A.work.map _ (fun a => congrArg (pack X.width) (funext (eq a))),
    fun a i => (eq a i) ▸ A.fit a i,A.short⟩

def scalar (A : X.Has v) (B : X.Has y) (C : X.Has z) (D : X.Has t) (E : X.Has s)
    (F : Formula) (small : F.weight ≤ 128) (f : α → Fin k → ℕ)
    (ok : ∀ a i, F.value (v a i) (y a i) (z a i) (t a i) (s a i) = f a i)
    (fit : ∀ a, Fits X.width (f a)) : X.Has f :=
  let data := A.work.append (B.work.append (C.work.append (D.work.append E.work)))
  let action : Task X.unit (fun a => combine X.width (v a) (y a) (z a) (t a) (s a))
      (fun a => pack X.width (f a)) :=
    ⟨1,by
      obtain ⟨j,b,h⟩ := X.lib.arithmetic A.short F small
      refine ⟨j,by simpa using b,fun a =>
        (h _ _ _ _ _ (A.fit a) (B.fit a) (C.fit a) (D.fit a) (E.fit a)).trans ?_⟩
      exact congrArg (pack X.width) (funext (ok a))⟩
  ⟨data.follow action,fit,A.short⟩

def compact (A : X.Has v) (f : α → Fin l → ℕ) (short : l ≤ X.cap)
    (ok : ∀ a, Compacts (v a) (f a)) : X.Has f :=
  let action : Task X.unit (fun a => Fin.append (pack X.width (v a))
      (fun _ : Fin 1 => X.data a ⟨0,X.pos⟩)) (fun a => pack X.width (f a)) :=
    ⟨1,by
      obtain ⟨j,b,h⟩ := X.lib.compact A.short short
      exact ⟨j,by simpa using b,fun a => h _ (A.fit a) _ (ok a) _⟩⟩
  ⟨(withRef A.work).follow action,by
    intro a i
    by_cases p : 0 < f a i
    · obtain ⟨j,h⟩ := ((ok a).same _ p).mpr ⟨i,rfl⟩
      exact h ▸ A.fit a j
    · exact lt_of_le_of_lt (Nat.eq_zero_of_not_pos p).le (Nat.two_pow_pos _),short⟩

def scan (A : X.Has v) (B : X.Has y) (C : X.Has q) (above : Bool)
    (f : α → Fin l → ℕ) (ok : ∀ a i, aggregate above (v a) (y a) (q a i) = f a i)
    (fit : ∀ a, Fits X.width (f a)) : X.Has f :=
  let data := A.work.append (B.work.append C.work)
  let action : Task X.unit (fun a => Fin.append (pack X.width (v a))
      (Fin.append (pack X.width (y a)) (pack X.width (q a)))) (fun a => pack X.width (f a)) :=
    ⟨1,by
      obtain ⟨j,b,h⟩ := X.lib.scan A.short C.short above
      exact ⟨j,by simpa using b,fun a =>
        (h _ _ _ (A.fit a) (B.fit a) (C.fit a)).trans (congrArg _ (funext (ok a)))⟩⟩
  ⟨data.follow action,fit,C.short⟩

def dot (A : X.Has v) (B : X.Has y) :
    X.Emits (fun a => Digit.binary X.width (∑ i, v a i * y a i)) :=
  (withRef (A.work.append B.work)).follow ⟨1,by
    obtain ⟨j,b,h⟩ := X.lib.dot A.short
    exact ⟨j,by simpa using b,fun a => h _ _ (A.fit a) (B.fit a) _⟩⟩

end Has
end Input
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
