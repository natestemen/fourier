import Fourier.StaircaseExchangeEmpty

/-!
# Operating the banks with only the two public lists of calls

The physical limits of the left and right lists are computed before
any action on the Young state. The longer index type of the proof
also contains empty slots. They only have an occupation flag, which
is set and reset locally. No extraction uses such a slot.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Compressed
open Contents Secondary Carrier.Circuit Reading.Bank Bands.Bank
open Young.Cut.Panel (Plan)

variable {X : Type} {n N v j b x : ℕ} {P : Plan N}

/-- The nonempty out-of-range case is unreachable for the two public
side capacities. Giving it the identity avoids any recursive fallback. -/
def localFlag (s : (A : Shape n) → Tableau A) :
    (Memory n → X → ℂ) →ₗ[ℂ] Memory n → X → ℂ :=
  if z : n = 0 then flagGate z s else LinearMap.id

def writeAt {I : Type} {ns : I → ℕ} (m : MemoryFile ns) (i : I) (a : Memory (ns i)) :=
  Function.update m i a

variable {k : Chunks.Key j → ℕ}

def swapIndex (p : Bool → ℕ) (v : ℕ) (D : Family k X)
    (d : Directions (Chunks.Key j)) (i : Chunks.Key j) :
    (Memory (k i) → X → ℂ) →ₗ[ℂ] Memory (k i) → X → ℂ :=
  if i.2.val < p i.1 then Carrier.Circuit.shift (D i) (Carrier.save (Bands.seeds v (d i)))
  else localFlag (Bands.seeds v (d i))

def install (p : Bool → ℕ) (v : ℕ) (D : Family k X) (d : Directions (Chunks.Key j)) :
    List (Chunks.Key j) → (X → ℂ) → MemoryFile k → X → ℂ
  | [], u => put (Reading.Bank.blank k) u
  | i::is, u => fun m => swapIndex p v D d i
      (put none (install p v D d is u (writeAt m i none))) (m i)

def clear (p : Bool → ℕ) (v : ℕ) (D : Family k X) (d : Directions (Chunks.Key j)) :
    List (Chunks.Key j) → (MemoryFile k → X → ℂ) → MemoryFile k → X → ℂ
  | [], u => u
  | i::is, u => clear p v D d is
      (fun m => swapIndex p v D d i (fun a => u (writeAt m i a)) (m i))

def Legal (k : Chunks.Key j → ℕ) (p : Bool → ℕ) :=
  ∀ i, p i.1 ≤ i.2.val → k i = 0

theorem legal (hx : x ≤ b) (hv : 0 < v) (inside : Within x b P) :
    Legal (Chunks.amount (j := j) P v) (pad x b v) := inside.zero hx hv

variable {p : Bool → ℕ} {D : Family k X} (d : Directions (Chunks.Key j))
    (law : ∀ i, Law (D i)) (ok : Legal k p)

include law ok

theorem swapIndex_eq (i : Chunks.Key j) (v : ℕ) :
    swapIndex p v D d i =
      Carrier.Circuit.shift (D i) (Carrier.save (Bands.seeds v (d i))) := by
  unfold swapIndex
  split
  · rfl
  next off =>
    rw [localFlag,dif_pos (ok i (Nat.le_of_not_lt off))]
    exact LinearMap.ext fun u => (flag_shift _ _ (law i) u).symm

theorem install_eq (is : List (Chunks.Key j)) (v : ℕ) (u : X → ℂ) :
    install p v D d is u = saveAll v D d is u := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    funext m
    rw [install,ih,swapIndex_eq d law ok,saveAll]
    rfl

theorem clear_eq (is : List (Chunks.Key j)) (v : ℕ) (u : MemoryFile k → X → ℂ) :
    clear p v D d is u = restoreAll v D d is u := by
  induction is generalizing u with
  | nil => rfl
  | cons i is ih =>
    rw [clear,ih,swapIndex_eq d law ok,restoreAll]
    rfl

end Fourier.Staircase.Exchange.Compressed
