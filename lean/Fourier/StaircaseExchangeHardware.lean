import Fourier.StaircaseExchangeGridRates

/-!
# A real virtual tie with two concrete open walks

The outer two terms use the same public size and opposite directions.
The pending phase and swap have exact hardware. The active region
retains its own child tape, scans and ordinary meetings.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Primary OpenRun
open Contents Secondary Stream
open Young.Cut.Panel (Plan)

variable {ι κ η : Type} [Fintype ι] [Fintype κ] [Fintype η]
    {N t b m x p r k l u v w z n d : ℕ} {P : Machine.Program}
    {req : Requests N (n+t)}
    {A B C D Z : Point N (n+t)}
    {G : Processor m N p r n}
    (o : OpenWord η (n+t) b m)
    (before : Grid ι (slots b m) (steps b m) G t z o.left)
    (after : Grid κ (slots b m) (steps b m) G t z o.right)

omit [Fintype η] in
include before after in
theorem OpenWord.hardware_prices
    (allowance : G.word.length+z ≤ ambient m*(d*(sizeBits N+p)^7))
    (shape : ∃ (N : ℕ) (H : Plan N) (a : Shapes H (blockWidth b) (chunks b)),
      o.stage.events = innerSync b x a)
    (active : o.stage.Cells b m (d*(sizeBits N+p)^7)) :
    o.Cells x (d*(sizeBits N+p)^7) :=
  ⟨shape,active,fun i h => (before.cost_each i h).trans allowance,
    fun i h => (after.cost_each i h).trans allowance⟩

theorem OpenWord.hardware_run
    (left : before.Images B A) (middle : o.packet.Images C D) (right : after.Images D Z)
    (lr : Machine.Run P A.pc B.pc
      ((reverse (Array.emit o.left (Array.order (slots b m) (steps b m)))).map Machine.token) k)
    (active : Runs P req p r B C (o.stage.tape (fun _ => []) m b x) l w)
    (sign : Machine.Run P C.pc D.pc (o.packet.circuit.map Machine.token) u)
    (rr : Machine.Run P D.pc Z.pc
      ((Array.emit o.right (Array.order (slots b m) (steps b m))).map Machine.token) v) :
    Runs P req p r A Z (o.tape x) (k+l+(u+v)) w := by
  let arr := Array.order (slots b m) (steps b m)
  let start : Piece (n+t) := ⟨reverse (Array.emit o.left arr),[],2*bits b m⟩
  let hit : Piece (n+t) := ⟨o.packet.circuit,[],0⟩
  let last : Piece (n+t) := ⟨Array.emit o.right arr,[],2*bits b m⟩
  have a := Runs.single (head := start) (req := req) (before.read_piece left lr)
  have f := Runs.single (head := last) (req := req) (after.emit_piece right rr)
  have hf := Runs.cons (head := hit) (o.packet.sign_piece middle sign) f
  have whole := (a.append active).append hf
  rw [max_self,Nat.zero_max,Nat.max_zero] at whole
  exact whole

end Fourier.Staircase.Exchange.Budget
