import Fourier.StaircaseRoutingNames
import Fourier.BooleanBatch
import Fourier.CordicPrepare

/-!
# Expanding interval requests into a gather program

Public offsets in consecutive slots can share the same start and length
wires. Beyond a variable interval's length the slot names its own blank
record. Slots beyond public capacity carry zero weight. No instruction
count depends on the actual interval lengths.
-/

namespace Fourier.Staircase.Routing.Interval
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Arithmetic.Cordic

variable {n k l d h : ℕ}

def endAt (k d : ℕ) := k+5*d+5*d+3*d

/-- The bank address of one slot. Compute the address sum and a range
test, then choose between the sum and a designated blank's label. -/
def slot (P : Program n k) (z : Fin (n+k)) (start len off blank : Word d (n+k)) :
    Bundle n (endAt k d) d :=
  let s := ripple false P z d start off
  let e := Nat.le_add_right k (5*d)
  let t := ripple true s.program (lift e z) d (lift e ∘ off) (lift e ∘ len)
  let f := Nat.le_add_right (k+5*d) (5*d)
  selectWord t.program t.flag d (lift f ∘ s.digits) (lift (e.trans f) ∘ blank)

theorem slot_keeps (P : Program n k) (z : Fin (n+k)) (start len off blank : Word d (n+k)) :
    Keeps P (slot P z start len off blank).program :=
  ((ripple_keeps false P z start off).trans (ripple_keeps _ _ _ _ _)
    (Nat.le_add_right _ _)).trans (select_keeps _ _ _ _) (by omega)

theorem slot_at (P : Program n k) (z : Fin (n+k)) (start len off blank : Word d (n+k))
    (x : Bits n) (hz : P.values x z = false)
    (fits : read P off x < read P len x → read P start x + read P off x < 2^d) :
    (slot P z start len off blank).number x =
      if read P off x < read P len x then read P start x + read P off x
      else read P blank x := by
  let s := ripple false P z d start off
  let e := Nat.le_add_right k (5*d)
  let t := ripple true s.program (lift e z) d (lift e ∘ off) (lift e ∘ len)
  let f := Nat.le_add_right (k+5*d) (5*d)
  have ks : Keeps P s.program := ripple_keeps _ _ _ _ _
  have kt : Keeps s.program t.program := ripple_keeps _ _ _ _ _
  have flag : t.program.values x t.flag = decide (read P off x < read P len x) := by
    refine (borrow_lt _ _ _ _ x ((ks.use e x z).trans hz)).trans ?_
    rw [ks.read,ks.read]
  refine (select_read t.program t.flag (lift f ∘ s.digits) (lift (e.trans f) ∘ blank) x).trans ?_
  rw [flag,kt.read,(ks.trans kt e).read]
  simp only [decide_eq_true_eq]
  split
  · next hi =>
    have eq : s.low x ≡ read P start x + read P off x + (P.values x z).toNat [MOD 2^d] :=
      ripple_mod _ _ _ _ _
    rw [hz,Bool.toNat_false,add_zero] at eq
    exact Nat.ModEq.eq_of_lt_of_lt eq (Compare.value_lt _) (fits hi)
  · rfl

structure Descriptors (n k d : ℕ) where
  P : Program n k
  zero : Fin (n+k)
  one : Fin (n+k)
  start : ℕ → Word d (n+k)
  len : ℕ → Word d (n+k)
  off : ℕ → Word d (n+k)
  blank : ℕ → Word d (n+k)
  name : ℕ → Word d (n+k)

namespace Descriptors
variable (A : Descriptors n k d)

def addr (x : Bits n) (i : ℕ) :=
  if read A.P (A.off i) x < read A.P (A.len i) x then
    read A.P (A.start i) x + read A.P (A.off i) x
  else read A.P (A.blank i) x

def batch : Arithmetic.Batch (Fin d) n k where
  endAt _ u := Interval.endAt u d
  ge _ _ := by unfold Interval.endAt; omega
  make i _ e Q :=
    let t := slot Q (lift e A.zero) (lift e ∘ A.start i) (lift e ∘ A.len i)
      (lift e ∘ A.off i) (lift e ∘ A.blank i)
    ⟨t.program,t.digits⟩
  keeps _ _ _ _ := slot_keeps _ _ _ _ _ _

def length (h : ℕ) := A.batch.size (2^h)
def keys (h : ℕ) := A.batch.compile A.P A.zero (2^h)

theorem price (h : ℕ) : A.length h ≤ k + 2^h*(13*d) := by
  refine A.batch.size_le ?_
  intro i hi u
  change Interval.endAt u d ≤ u + 13*d
  unfold Interval.endAt
  omega

theorem ge (h : ℕ) : k ≤ A.length h := A.batch.size_ge _
theorem keeps (h : ℕ) : Keeps A.P (A.keys h).tape := A.batch.compile_keeps _ _ _

def source (i : Fin (2^h)) : Word d (n+A.length h) :=
  fun j => (A.keys h).output (i.val,j)

theorem at_source (x : Bits n) (hz : A.P.values x A.zero = false)
    (fit : ∀ i < 2^h, A.addr x i < 2^d) (i : Fin (2^h)) :
    read (A.keys h).tape (A.source i) x = A.addr x i.val := by
  let spec := fun j (v : Bits d) => Compare.value v = A.addr x j
  refine A.batch.compile_correct A.P A.zero x spec ?_ i.val i.isLt
  intro j hj l e Q keep
  refine (slot_at Q (lift e A.zero) (lift e ∘ A.start j) (lift e ∘ A.len j)
    (lift e ∘ A.off j) (lift e ∘ A.blank j) x ((keep.use e x _).trans hz) ?_).trans ?_
  · rw [keep.read,keep.read,keep.read]
    intro on
    have := fit j hj
    rwa [addr,if_pos on] at this
  · rw [keep.read,keep.read,keep.read,keep.read]; rfl

def data (l h : ℕ) : Gather.Bank n (A.length h) h d (2*h+1) where
  tape := (A.keys h).tape
  z := lift (A.ge h) A.zero
  one := lift (A.ge h) A.one
  source := A.source
  val i := literal (lift (A.ge h) A.zero) (lift (A.ge h) A.one) (2*h+1) (l-i.val)
  request i := lift (A.ge h) ∘ A.name i.val

/-- The public ordering weight `l-j` places distinct operands in their
specified order at leaves. At a branch only positivity matters. -/
def weight (j : Fin l) : ℕ := l - j.val

theorem weight_dec (l : ℕ) : StrictAnti (weight (l := l)) := by
  intro i j hij
  unfold weight
  omega

theorem requests (x : Bits n) (hz : A.P.values x A.zero = false) (ho : A.P.values x A.one = true)
    (cap : l ≤ 2^h) (fit : ∀ i < 2^h, A.addr x i < 2^d)
    (pos : Fin l → Fin (2^h))
    (link : ∀ j i, A.addr x j.val = read A.P (A.name i.val) x ↔ pos j = i) :
    Join.Requests (A.data l h) x (front cap) pos weight := by
  have zero := ((A.keeps h).use (A.ge h) x _).trans hz
  have one := ((A.keeps h).use (A.ge h) x _).trans ho
  have bound : l < 2^(2*h+1) := by
    have hc := Join.count_bits cap
    by_cases hl : 0 < l
    · exact (Nat.le_mul_of_pos_left _ hl).trans_lt hc
    · have : 0 < (2:ℕ)^(2*h+1) := by positivity
      omega
  have number (i : Fin (2^h)) : read (A.data l h).tape ((A.data l h).val i) x = l-i.val :=
    read_literal _ _ _ _ zero one _ _ (by omega)
  refine ⟨zero,one,fun j => number _,?_,?_,fun j => by unfold weight; omega,
    Join.count_bits cap,fun j => Nat.sub_le _ _⟩
  · intro j i
    rw [← Digit.value_injective.eq_iff]
    change read (A.keys h).tape (A.source (front cap j)) x =
      read (A.keys h).tape (lift (A.ge h) ∘ A.name i.val) x ↔ _
    rw [A.at_source x hz fit,(A.keeps h).read]
    exact link j i
  · intro i hi
    rw [number]
    exact Nat.sub_eq_zero_of_le (by
      by_contra! lt
      exact hi ⟨⟨i.val,lt⟩,Fin.ext rfl⟩)

variable {t D C r m : ℕ}

/-- The initial program creates the interval descriptions. Address
expansion itself needs at most 13 additional Boolean instructions per
bit per slot, absorbed by increasing the coefficient by 52. -/
theorem sizes (bounds : Join.Sizes t D C h d (2*h+1) r k) :
    Join.Sizes t D (C+52) h d (2*h+1) r (A.length h) := by
  refine ⟨bounds.scanned,bounds.levels,bounds.record,(A.price h).trans ?_⟩
  have hr := bounds.record
  have hh := Nat.mul_le_mul bounds.scanned
    ((by omega : d ≤ D).trans (Nat.le_self_pow (by decide : 4 ≠ 0) D))
  linarith only [hh,bounds.expand]

def node (l : ℕ) (bounds : Join.Sizes t D C h d (2*h+1) r k) (cap : 2^h ≤ m) :
    Node n m r D (C+52) t :=
  ⟨h,d,2*h+1,A.length h,A.data l h,A.sizes bounds,cap⟩

theorem leaf (x : Bits n) (hz : A.P.values x A.zero = false) (ho : A.P.values x A.one = true)
    (bounds : Join.Sizes t D C h d (2*h+1) r k) (cap : 2^h ≤ m)
    (len : l ≤ 2^h) (fit : ∀ i < 2^h, A.addr x i < 2^d)
    (pos : Fin l ↪ Fin (2^h))
    (link : ∀ j i, A.addr x j.val = read A.P (A.name i.val) x ↔ pos j = i)
    (w : Circuit (l*r)) :
    Tree.Legal x (.leaf (A.node l bounds cap) w) [⟨l,pos.trans (front cap),w⟩] :=
  .leaf _ _ (A.requests x hz ho len fit pos link) (weight_dec l)

theorem cover {u : ℕ} (x : Bits n) (hz : A.P.values x A.zero = false)
    (ho : A.P.values x A.one = true) (bounds : Join.Sizes t D C h d (2*h+1) r k)
    (cap : 2^h ≤ m) (len : l ≤ 2^h) (limit : l ≤ u)
    (fit : ∀ i < 2^h, A.addr x i < 2^d) (pos : Fin l → Fin (2^h))
    (link : ∀ j i, A.addr x j.val = read A.P (A.name i.val) x ↔ pos j = i)
    (es : List (Event m r)) (all : ∀ e ∈ es, ∀ i, ∃ j, (pos j).val = (e.addr i).val) :
    (A.node l bounds cap).Cover x u es :=
  ⟨l,front len,pos,weight,limit,A.requests x hz ho len fit pos link,all⟩

end Descriptors
end Fourier.Staircase.Routing.Interval
