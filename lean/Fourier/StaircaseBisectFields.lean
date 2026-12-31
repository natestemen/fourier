import Fourier.StaircaseBisectReduction

/-!
# Data for the coherent Beneš control computation

All signals are functions of a common input label. Reading a signal
means that one fixed wire has the required value for every label. In
particular a recursive call cannot choose its input addresses based on
the unknown permutation.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT Boolean Boolean.Arithmetic

variable {ι : Type} {n b d : ℕ} {X : ι → Bits n}

structure File (X : ι → Bits n) where
  size : ℕ
  tape : Program n size

namespace File

def Has (P : File X) (f : ι → Bool) : Prop :=
  ∃ j, ∀ i, P.tape.values (X i) j = f i

def Constants (P : File X) : Prop := ∀ v, P.Has (fun _ => v)

def Number (P : File X) (f : ι → ℕ) : Prop :=
  ∀ j, P.Has (fun i => (f i).testBit j)

def Array (P : File X) (f : ι → Fin b → ℕ) : Prop :=
  ∀ j, P.Number (fun i => f i j)

def Perm (P : File X) (g : ι → GroupN b) : Prop :=
  P.Array (fun i j => (g i j).val)

def Colors (P : File X) (f : ι → Fin b → Bool) : Prop :=
  ∀ j, P.Has (fun i => f i j)

def Stream (P : File X) (s : ι → List Bool) : Prop :=
  ∃ l : List (Fin (n+P.size)), ∀ i, l.map (P.tape.values (X i)) = s i

structure Grows (P Q : File X) (budget : ℕ) : Prop where
  ge : P.size ≤ Q.size
  le : Q.size ≤ P.size + budget
  saved : Keeps P.tape Q.tape

variable {P Q U : File X} {s t : ℕ}

theorem Grows.refl (P : File X) : P.Grows P 0 := ⟨le_rfl,le_rfl,keeps_refl _⟩

theorem Grows.trans (h : P.Grows Q s) (k : Q.Grows U t) : P.Grows U (s+t) := by
  refine ⟨h.ge.trans k.ge,?_,h.saved.trans k.saved h.ge⟩
  have := h.le
  have := k.le
  omega

theorem Grows.mono (h : P.Grows Q s) (e : s ≤ t) : P.Grows Q t :=
  ⟨h.ge,h.le.trans (Nat.add_le_add_left e _),h.saved⟩

theorem Grows.bit (h : P.Grows Q s) {f : ι → Bool} (e : P.Has f) : Q.Has f := by
  obtain ⟨j,hj⟩ := e
  exact ⟨lift h.ge j,fun i => (h.saved.use h.ge (X i) j).trans (hj i)⟩

theorem Grows.constants (h : P.Grows Q s) (e : P.Constants) : Q.Constants :=
  fun _ => h.bit (e _)

theorem Grows.num (h : P.Grows Q s) {f : ι → ℕ} (e : P.Number f) : Q.Number f :=
  fun _ => h.bit (e _)

theorem Grows.array (h : P.Grows Q s) {f : ι → Fin b → ℕ} (e : P.Array f) : Q.Array f :=
  fun _ => h.num (e _)

theorem Grows.perm (h : P.Grows Q s) {g : ι → GroupN b} (e : P.Perm g) : Q.Perm g :=
  h.array e

theorem Grows.colors (h : P.Grows Q s) {g : ι → Fin b → Bool} (e : P.Colors g) : Q.Colors g :=
  fun _ => h.bit (e _)

theorem Grows.stream (h : P.Grows Q s) {f : ι → List Bool} (a : P.Stream f) :
    Q.Stream f := by
  obtain ⟨l,el⟩ := a
  refine ⟨l.map (lift h.ge),fun i => ?_⟩
  rw [List.map_map,← el]
  exact List.map_congr_left (fun j _ => h.saved.use h.ge _ j)

theorem Constants.num (h : P.Constants) (a : ℕ) : P.Number (fun _ => a) :=
  fun _ => h _

theorem Constants.array (h : P.Constants) (f : Fin b → ℕ) :
    P.Array (fun _ => f) := fun j => h.num (f j)

theorem Constants.perm (h : P.Constants) (g : GroupN b) : P.Perm (fun _ => g) :=
  fun _ => h.num _

theorem Constants.stream (h : P.Constants) (l : List Bool) :
    P.Stream (fun _ => l) := by
  choose z hz using h
  refine ⟨l.map z,fun i => ?_⟩
  rw [List.map_map,show P.tape.values (X i) ∘ z = id from funext fun b => hz b i,List.map_id]

theorem Stream.append {l t : ι → List Bool} (h : P.Stream l) (k : P.Stream t) :
    P.Stream (fun i => l i ++ t i) := by
  obtain ⟨a,ha⟩ := h
  obtain ⟨b,hb⟩ := k
  exact ⟨a++b,fun i => by rw [List.map_append,ha,hb]⟩

theorem Stream.reverse {l : ι → List Bool} (h : P.Stream l) :
    P.Stream (fun i => (l i).reverse) := by
  obtain ⟨a,ha⟩ := h
  exact ⟨a.reverse,fun i => by rw [List.map_reverse,ha]⟩

theorem Number.half {f : ι → ℕ} (h : P.Number f) :
    P.Number (fun i => f i / 2) := by
  intro j
  simpa only [Nat.testBit_succ] using h (j+1)

theorem Has.num {f : ι → Bool} (h : P.Has f) (c : P.Constants) (v : ℕ) :
    P.Number (fun i => 2*v+(f i).toNat) := by
  intro j
  cases j with
  | zero =>
    have eq : (fun i => (2*v+(f i).toNat).testBit 0) = f := by
      funext i
      cases e : f i <;> simp [Nat.testBit_zero]
    rwa [eq]
  | succ j =>
    have eq (i : ι) : (2*v+(f i).toNat) / 2 = v := by
      cases e : f i <;> simp
      omega
    simp only [Nat.testBit_succ,eq]
    exact c _

theorem Number.bool {f : ι → Bool} (h : P.Number (fun i => (f i).toNat)) :
    P.Has f := by
  have eq : (fun i => (f i).toNat.testBit 0) = f := by
    funext i
    cases e : f i <;> rfl
  exact eq ▸ h 0

end File
end Fourier.Staircase.Bisection.Controls
